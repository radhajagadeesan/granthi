open Qpl_surface.Source
let%source bad (s : (q, q) plus) =
  match s with
  | Left a when true -> Left a | Right b -> Right b
