(* Emitted by the real PPX. The numerical oracle is independent of the IR. *)
open Qpl_surface
open Source

let%source offer (p : ((q, q) plus, (q, q) lolli) tensor) =
  let (s, u) = split p in
  match s with
  | Left x -> Left (u x)
  | Right y -> Right (y, u)

let%source finish (s : (q, (q, (q, q) lolli) tensor) plus) =
  match s with
  | Right p -> Right (let (y, u) = split p in u y)
  | Left x -> Left x

let%source together (p : ((q, q) plus, (q, q) lolli) tensor) =
  let (s, u) = split p in
  match (match s with
         | Left x -> Left (u x)
         | Right y -> Right (y, u)) with
  | Left x -> Left x
  | Right p -> Right (let (y, f) = split p in f y)

let%source direct (p : ((q, q) plus, (q, q) lolli) tensor) =
  let (s, u) = split p in
  match s with
  | Left x -> Left (u x)
  | Right y -> Right (u y)

let%source first (s : (q, q) plus) =
  match s with
  | Left x -> Left (h x)
  | Right y -> Right (z y)

let%source order (f : (q, q) lolli) (g : (q, q) lolli) (s : (q, q) plus) =
  match s with
  | Left v -> Left (g (f v))
  | Right v -> Right (f (g v))

let%source distribute (a : 'a S.t) (b : 'b S.t) (c : 'c S.t)
    (p : (('a, 'b) plus, 'c) tensor) =
  let (s, u) = split p in
  match s with
  | Left x -> Left (x, u)
  | Right y -> Right (y, u)

let%source nested (s : ((q, q) plus, q) plus) =
  match s with
  | Left x -> Left (match x with Left a -> Left (h a) | Right b -> Right (z b))
  | Right p -> Right (x p)

let () =
  let l = S.lolli q q and qq = S.plus q q in
  let f = Op.seal ~domain:(S.tensor qq l) ~codomain:(S.plus q (S.tensor q l)) offer in
  let g = Op.seal ~domain:(S.plus q (S.tensor q l)) ~codomain:qq finish in
  let row name t = Printf.printf "%s\t%s\n" name (Bridge.term_for_transport (emit t)) in
  row "offer" offer;
  row "finish" finish;
  row "together" together;
  row "direct" direct;
  row "first" first;
  row "order" order;
  row "distribute" (distribute q q l);
  row "nested" nested;
  row "composed" (Op.value (Op.compose f g));
  row "closed" (Op.value (Op.plus Op.h Op.z));
  row "identity" (Op.value (Op.plus (Op.id l) (Op.id l)))
