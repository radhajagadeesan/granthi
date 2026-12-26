open Qpl_surface.Source
let%source bad (s : (q, q) plus) (u : q) (v : q) =
  match s with Left a -> Left (a,u) | Right b -> Right (b,v)
