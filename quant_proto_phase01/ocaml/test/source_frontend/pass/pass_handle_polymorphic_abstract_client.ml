open Qpl_surface.Source

let%source instrument
    (a : 'a Ground.t) (b : 'b S.t) (k : 'k S.t) (c : 'c Ground.t)
    (u : ('a, ('b, 'k) tensor) lolli)
    (client : (('a, 'b) lolli, 'c) lolli) =
  let%handle f = u in
  client f

(* Expected: 'c tensor 'k. Also instantiate B and K at arrow-containing types. *)
