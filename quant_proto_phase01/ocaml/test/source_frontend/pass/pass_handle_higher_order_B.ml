open Qpl_surface.Source

let%source indirect
    (u : (q, (q, q) tensor) lolli)
    (v : (q, (((q, q) lolli, q) lolli, q) tensor) lolli)
    (input : q) =
  let%handle f = u and g = v in
  (g input) f

(* f is used as a function value, with no visible call f argument. *)
