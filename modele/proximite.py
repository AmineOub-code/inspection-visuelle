"""Petit calcul ONNX pour le navigateur : pour chaque morceau, sa ressemblance avec le morceau le plus proche de la banque."""
import sys

import onnx
from onnx import TensorProto, helper

graphe = helper.make_graph(
    [helper.make_node("Transpose", ["banque"], ["t"], perm=[1, 0]),
     helper.make_node("MatMul", ["morceaux", "t"], ["r"]),
     helper.make_node("ReduceMax", ["r"], ["ressemblance"], axes=[1], keepdims=0)],
    "proximite",
    [helper.make_tensor_value_info("morceaux", TensorProto.FLOAT, ["n", "d"]),
     helper.make_tensor_value_info("banque", TensorProto.FLOAT, ["m", "d"])],
    [helper.make_tensor_value_info("ressemblance", TensorProto.FLOAT, ["n"])])
modele = helper.make_model(graphe, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
onnx.checker.check_model(modele)
onnx.save(modele, sys.argv[1] if len(sys.argv) > 1 else "modele/proximite.onnx")
