"""Exporte en ONNX le début d'un ResNet pré-entraîné sur ImageNet (torchvision). À lancer une fois, avec PyTorch.

    python modele/exporter.py resnet18 modele/resnet18.onnx --compact
"""
import argparse

import numpy as np
import onnx
import torch
import torch.nn.functional as F
import torchvision
from onnx import TensorProto, helper, numpy_helper


class Morceaux(torch.nn.Module):
    def __init__(self, nom: str):
        super().__init__()
        poids = {"resnet18": "IMAGENET1K_V1", "wide_resnet50_2": "IMAGENET1K_V1"}[nom]
        r = getattr(torchvision.models, nom)(weights=poids)
        self.debut = torch.nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.couche2, self.couche3 = r.layer2, r.layer3

    def forward(self, image):
        a = self.couche2(self.debut(image))
        b = self.couche3(a)
        # chaque morceau regarde aussi ses 8 voisins, puis chaque couche pèse autant que l'autre
        a = F.normalize(F.avg_pool2d(a, 3, 1, 1), dim=1)
        b = F.normalize(F.interpolate(F.avg_pool2d(b, 3, 1, 1), scale_factor=2.0, mode="bilinear", align_corners=False), dim=1)
        return (torch.cat([a, b], 1) / 2 ** 0.5).flatten(2).transpose(1, 2)


def compacter(chemin: str) -> None:
    """Poids stockés sur 16 bits et reconvertis au chargement : fichier deux fois plus léger pour le navigateur."""
    m = onnx.load(chemin)
    noeuds = []
    for poids in list(m.graph.initializer):
        if poids.data_type == TensorProto.FLOAT and np.prod(poids.dims) > 256:
            court = numpy_helper.from_array(numpy_helper.to_array(poids).astype(np.float16), poids.name + "_16")
            m.graph.initializer.remove(poids)
            m.graph.initializer.append(court)
            noeuds.append(helper.make_node("Cast", [court.name], [poids.name], to=TensorProto.FLOAT))
    reste = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(noeuds + reste)
    onnx.checker.check_model(m)
    onnx.save(m, chemin)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("nom")
    a.add_argument("sortie")
    a.add_argument("--compact", action="store_true")
    o = a.parse_args()
    modele = Morceaux(o.nom).eval()
    essai = torch.randn(2, 3, 256, 256)
    torch.onnx.export(modele, essai, o.sortie, input_names=["image"], output_names=["morceaux"],
                      dynamic_axes={"image": {0: "n", 2: "h", 3: "l"}, "morceaux": {0: "n", 1: "m"}}, opset_version=17, dynamo=False)
    if o.compact:
        compacter(o.sortie)
    import onnxruntime as ort
    essai = torch.randn(1, 3, 512, 512)   # autre taille que celle de l'export : la taille doit rester libre
    ecart = np.abs(ort.InferenceSession(o.sortie).run(None, {"image": essai.numpy()})[0] - modele(essai).detach().numpy()).max()
    print(f"{o.sortie} : écart maximal avec PyTorch {ecart:.1e}")
    assert ecart < 2e-3
