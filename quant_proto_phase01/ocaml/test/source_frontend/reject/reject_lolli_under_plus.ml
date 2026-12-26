open Qpl_surface.Source
let%source bad (s : ((q, q) lolli, q) plus) (a : q) =
  case s ~left_:a ~right_:a
