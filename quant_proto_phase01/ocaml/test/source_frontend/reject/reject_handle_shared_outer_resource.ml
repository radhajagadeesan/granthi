open Qpl_surface.Source
let%source bad
    (wrap : (q, (q, (q, q) tensor) lolli) lolli) (a : q) =
  let%handle f = wrap a in
  f a
