(* Both coherent arms must have exactly the same result type. *)

open Qpl_surface.Source

let%source bad (b : qbool) (x : q) (y : qbool) =
  casepar b
    ~zero:(x, y)
    ~one_:(y, x)

let _ = bad
