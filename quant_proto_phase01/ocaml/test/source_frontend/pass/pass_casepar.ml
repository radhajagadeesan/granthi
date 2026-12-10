open Qpl_surface.Source

let%source bool_choice (b : qbool) (f : (q, q) lolli) =
  casepar b ~zero:f ~one_:f

let%source sum_choice (s : (q, q) plus) (f : (q, q) lolli) =
  casepar s ~left_:f ~right_:f

let%source applied (b : qbool) (f : (q, q) lolli) (k : (qbool, one) lolli) (x : q) =
  ((casepar b ~zero:f ~one_:f) k) x

let _ = bool_choice, sum_choice, applied
