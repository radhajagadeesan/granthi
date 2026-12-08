open Qpl_surface.Source
let%source bad
    (u : ((q, q) lolli, (q, q) tensor) lolli)
    (a : (q, q) lolli) =
  let%handle f = u in
  f a
(* Arrow(q,q) has the same physical width as tensor(q,q); still forbidden. *)
