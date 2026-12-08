open Qpl_surface.Source

let%source three
    (u : (qbool, (qbool, qbool) tensor) lolli)
    (v : (qbool, (qbool, qbool) tensor) lolli)
    (w : (qbool, (qbool, qbool) tensor) lolli)
    (input : qbool) =
  let (answer, ((ku, kv), kw)) = split (
    let%handle f = u and g = v and h = w in
    h (g (f input))
  ) in
  (answer, (kw, (kv, ku)))

(* Source input to split must be C tensor ((Ku tensor Kv) tensor Kw). *)
