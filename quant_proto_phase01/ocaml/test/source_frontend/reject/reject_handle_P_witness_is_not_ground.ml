open Qpl_surface.Source
let%source bad (a : 'a P.t)
    (u : ('a, (q, q) tensor) lolli) (input : 'a) =
  let%handle f = u in
  f input
(* First-order evidence alone must not certify the generic domain as ground. *)
