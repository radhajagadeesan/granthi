(* Both coherent arms must consume the same nominal linear context. *)

open Qpl_surface.Source

let%source bad (b : qbool) (u : (q, q) lolli) (v : (q, q) lolli) =
  casepar b
    ~zero:u
    ~one_:v

let _ = bad
