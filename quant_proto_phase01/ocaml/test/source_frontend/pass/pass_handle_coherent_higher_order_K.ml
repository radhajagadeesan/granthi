open Qpl_surface.Source

let%source coherent
    (u : (q, (q, (q, (q, q) tensor) lolli) tensor) lolli)
    (tag : qbool) (input : q) (later : q) =
  let ((tag_out, answer), k) = split (
    let%handle f = u in
    case tag ~zero:(f input) ~one_:(z (f input))
  ) in
  let (s, aout) = split (k later) in
  ((tag_out, answer), (s, aout))

(* C = qbool tensor q is ground. K is outside the case result.
   f/input occur in both branches under the existing additive context rule. *)
