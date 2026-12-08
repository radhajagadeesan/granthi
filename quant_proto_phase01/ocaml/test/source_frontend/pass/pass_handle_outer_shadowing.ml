open Qpl_surface.Source

let%source shadow (f : (q, (q, q) tensor) lolli) (input : q) =
  let%handle f = f in
  f input

(* RHS f resolves to the outer provider; body f is the new stripped interface. *)
