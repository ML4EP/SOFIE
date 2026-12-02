#!/usr/bin/env python3
"""
Generate ONNX test models for the GPU element-wise fusion, whose chains may contain steps with
several inputs. The tests compute their references in C++, from the constants below.

Models created
--------------
  EltwiseChain.onnx  float x[4, 8], outputs y and z:
      a = Add(x, b)          b[8]: a is read twice, so Add runs alone
      s = Sigmoid(a)         chain 1 starts here
      m = Mul(a, s)          reads a from outside the chain
      d = Div(m, k)          k: a scalar constant
      y = Sub(x, d)          the chain value is the second operand; reads x
      p = Mul(w, x)          chain 2 starts at a binary op; w[4, 1] broadcasts over columns
      z = Relu(p)
  Expected kernels: Add, chain 1 (Sigmoid, Mul, Div, Sub) and chain 2 (Mul, Relu).

Usage:
    cd test/input_models
    python3 ElementwiseFusionModelGenerator.py
"""

import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

ROWS, COLS = 4, 8


def constant(name, values, shape):
    return numpy_helper.from_array(np.array(values, dtype=np.float32).reshape(shape), name)


def emit_eltwise_chain():
    name = "EltwiseChain"
    nodes = [
        helper.make_node("Add", ["x", "b"], ["a"]),
        helper.make_node("Sigmoid", ["a"], ["s"]),
        helper.make_node("Mul", ["a", "s"], ["m"]),
        helper.make_node("Div", ["m", "k"], ["d"]),
        helper.make_node("Sub", ["x", "d"], ["y"]),
        helper.make_node("Mul", ["w", "x"], ["p"]),
        helper.make_node("Relu", ["p"], ["z"]),
    ]
    # b[j] = 0.25 * j - 1, k = 2, w[i] = i - 1.5 (the test uses the same values)
    initializers = [
        constant("b", [0.25 * j - 1.0 for j in range(COLS)], [COLS]),
        constant("k", [2.0], []),
        constant("w", [i - 1.5 for i in range(ROWS)], [ROWS, 1]),
    ]
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [ROWS, COLS])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [ROWS, COLS]),
         helper.make_tensor_value_info("z", TensorProto.FLOAT, [ROWS, COLS])],
        initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    path = os.path.join(OUT_DIR, f"{name}.onnx")
    onnx.save(model, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    emit_eltwise_chain()
