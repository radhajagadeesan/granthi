open Qpl_surface.Source
let%source bad (u : (q, (q, q) tensor) lolli) (a : q) =
  let%handle f = u in
  a
