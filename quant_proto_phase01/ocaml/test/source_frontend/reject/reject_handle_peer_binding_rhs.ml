open Qpl_surface.Source
let%source bad (u : (q, (q, q) tensor) lolli) (a : q) =
  let%handle f = u and g = f in
  g (f a)
