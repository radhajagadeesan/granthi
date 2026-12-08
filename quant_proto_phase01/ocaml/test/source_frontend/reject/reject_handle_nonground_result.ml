open Qpl_surface.Source
let%source bad (u : (q, (q, q) tensor) lolli) =
  let%handle f = u in
  f
(* Interface is used once, but body result C is an arrow. *)
