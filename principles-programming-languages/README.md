[← All courses](https://github.com/ryana79/coursework-portfolio)　/　[Languages and numerical methods](https://github.com/ryana79/coursework-portfolio#languages-and-numerical-methods)

# Principles of Programming Languages

[Recursion](assignment1/) · [Higher-order functions](assignment2/) · [IMP evaluator](assignment3/assignment3/src/eval.ml) · [Sample programs](assignment3/assignment3/programs/)

The [IMP interpreter](assignment3/assignment3/) parses and evaluates small programs. The first two assignments cover lists, recursion, folds and combinators.

### Course materials

[Early practice](Week%202/) · [Parser reference](Parsing-main/parser.ml) · [Type inference reference](TypeInference-main/infer.ml)

### Prerequisites
- OCaml (tested with OCaml 4.x toolchain)
- `make`
- For assignment3: `ocamllex` and `ocamlyacc` (usually included with OCaml)

### Quick start
- Assignment 1:
  - `cd assignment1`
  - `make`
  - `./assignment1`  # runs the built-in tests
- Assignment 2:
  - `cd assignment2`
  - `make`
  - `./assignment2`  # runs the built-in tests
- Assignment 3:
  - `cd assignment3/assignment3`
  - `make`
  - `./imp`  # runs the built-in tests; sample programs are in `programs/`

### Notes
- Build artifacts and platform files are ignored via `.gitignore`.
- The `Parsing-main/` and `TypeInference-main/` folders are separate projects and include their own README and build steps.
