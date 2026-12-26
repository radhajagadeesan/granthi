open Qpl_surface.Source
let%source bad (a : 'a S.t) (s : ('a, q) plus) (x : q) =
  casepar s ~left_:x ~right_:x
