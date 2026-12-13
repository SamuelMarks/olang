(** Wave 6 LIT test: `olang-bc` fast bytecode compiler (`compile`), VM (`run`), `repl`, and time-travel `debug`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#bytecode-vm-interactive-toplevel-generators-and-lsp
   RUN: rm -rf %t.dir && mkdir -p %t.dir
   RUN: %olang_bc compile %s -o %t.dir/prog.bc
   RUN: %olang_bc run %t.dir/prog.bc | %FileCheck %s --check-prefix=VM
   RUN: %olang_bc repl -e "let sq x = x * x;;" -e "print_int (sq 9); print_newline ();;" | %FileCheck %s --check-prefix=REPL
   RUN: %olang_bc debug %t.dir/prog.bc -e "step" -e "step" -e "backstep" -e "continue" | %FileCheck %s --check-prefix=DBG
*)

(* VM: bc_fib_10=55
   REPL: 81
   DBG: (pc=1, step=1)
   DBG-NEXT: (pc=2, step=2)
   DBG-NEXT: (pc=1, step=1)
   DBG-NEXT: Finished
*)

(** Computes the [n]-th Fibonacci integer inside the `olangrun` bytecode VM. *)
let rec fib (n : int) : int =
  if n <= 1 then n else fib (n - 1) + fib (n - 2)

(** Entrypoint printing `bc_fib_10=55`. *)
let () =
  print_string "bc_fib_10=";
  print_int (fib 10);
  print_newline ()
