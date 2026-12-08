open Qpl_surface.Source

let%source coherent_phase
    (u : (q, (q, (q, (q, q) tensor) lolli) tensor) lolli)
    (tag : qbool) (input : q) (later : q) =
  let ((tag_out, answer), k) = split (
    let%handle f = u in
    case tag ~zero:(f input) ~one_:(z (x (z (x (f input)))))
  ) in
  let (s, aout) = split (k later) in
  ((tag_out, answer), (s, aout))

(* The one branch contributes -I; its phase is relative to the zero branch. *)
