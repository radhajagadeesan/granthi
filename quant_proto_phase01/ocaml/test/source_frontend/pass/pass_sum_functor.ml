open Qpl_surface.Source

let%source carry (p : ((q, q) lolli, q) plus) = p
let%source keep (a : 'a S.t) (input : ('a, q) plus) = input

let%source map (a : 'a S.t) (b : 'b S.t) (c : 'c S.t)
    (u : ('a, 'c) lolli) (s : ('a, 'b) plus) =
  match s with
  | Left x -> Left (u x)
  | Right y -> Right (y, u)

let _ = carry, keep, map
