open Qpl_surface.Source
let%source bad (s : (q, q) plus) =
  match s with
  | Left a -> Left a
