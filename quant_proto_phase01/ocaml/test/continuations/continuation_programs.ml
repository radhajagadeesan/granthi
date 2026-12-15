(* Source programs for the continuation frontend: the capture d_{P,Q,R} and
   the handling family e_n, written in the sealed Source API and in the
   [let%source]/[let%handle] surface.  Shared by the bridge test
   (test_source_continuations) and the fixture dumper
   (dump_continuation_fixtures), so the terms the Python oracles judge are
   the terms OCaml emits.

   Concrete providers need a context (their extra K comes from somewhere),
   and the concise surface has no lambda syntax, so providers are sealed
   lambdas with free Source variables, and the surface programs take the
   providers as parameters and are instantiated by [app]. *)

open Qpl_surface
open Source

let qq = S.tensor q q
let qq_l = S.lolli q q

(* ------------------------------------------------------------------ *)
(* Declared datatypes: padded codes and a zero-width factor             *)
(* ------------------------------------------------------------------ *)

type d1 = Only [@@source.datatype]
type d3 = A | B | C [@@source.datatype]
type d5 = P0 | P1 | P2 | P3 | P4 [@@source.datatype]

(* ------------------------------------------------------------------ *)
(* Capture                                                              *)
(* ------------------------------------------------------------------ *)

let d_q = capture Ground.q q Ground.q

(* λx. let (p, k) = d(λh. H (h (H x))) in k (Z p)  :  q ⊸ q   (= X) *)
let closed_hzh : (empty, (q, q) lolli) term =
  lam ~name:"x" q q
    { run_lam =
        fun x ->
          let captured =
            lam ~name:"h" qq_l q
              { run_lam =
                  fun h ->
                    Op.apply Op.h
                      (app (use h) (Op.apply Op.h (use x)) (UL (UR U0))) }
          in
          let_tensor ~left_name:"p" ~right_name:"k" q qq_l
            (Op.apply d_q captured)
            { run_split =
                fun p k -> app (use k) (Op.apply Op.z (use p)) (UR (UL U0)) }
            (UL U0) }

(* the neutral readout λa. let (p,k) = d(a) in k (H p), and the ordinary
   application λa. a (λy. H y) it must agree with *)
let x_ty = S.lolli qq_l q

let neutral_h : (empty, (((q, q) lolli, q) lolli, q) lolli) term =
  lam ~name:"a" x_ty q
    { run_lam =
        fun a ->
          let_tensor ~left_name:"p" ~right_name:"k" q qq_l
            (Op.apply d_q (use a))
            { run_split =
                fun p k -> app (use k) (Op.apply Op.h (use p)) (UR (UL U0)) }
            (UL U0) }

let direct_h : (empty, (((q, q) lolli, q) lolli, q) lolli) term =
  lam ~name:"a" x_ty q
    { run_lam =
        fun a ->
          app (use a)
            (lam ~name:"y" q q { run_lam = fun y -> Op.apply Op.h (use y) })
            (UL U0) }

(* the capture through Op.value and Op.compose: λx. twist (d x) against the
   direct λa. let (p,k) = d a in (k, p) *)
let compose_capture_twist : (empty, (((q, q) lolli, q) lolli, ((q, q) lolli, q) tensor) lolli) term =
  Op.value (Op.compose d_q (Op.twist q qq_l))

let direct_capture_twist : (empty, (((q, q) lolli, q) lolli, ((q, q) lolli, q) tensor) lolli) term =
  lam ~name:"a" x_ty (S.tensor qq_l q)
    { run_lam =
        fun a ->
          let_tensor ~left_name:"p" ~right_name:"k" q qq_l
            (Op.apply d_q (use a))
            { run_split = fun p k -> pair (use k) (use p) (UR (UL U0)) }
            (UL U0) }

(* The two inverse laws, at any ground P, R and Source Q:
     λa. let (p,k) = d(a) in λh. k (h p)          = id on (P ⊸ Q) ⊸ R
     λpk. d(λh. let (p,k) = pk in k (h p))        = id on P ⊗ (Q ⊸ R) *)
let resume_of_capture
    (type p qt r) (pg : p Ground.t) (qs : qt S.t) (rg : r Ground.t) =
  let ps = Ground.to_s pg and rs = Ground.to_s rg in
  let xt = S.lolli (S.lolli ps qs) rs in
  let d = capture pg qs rg in
  lam ~name:"a" xt xt
    { run_lam =
        fun a ->
          let_tensor ~left_name:"p" ~right_name:"k" ps (S.lolli qs rs)
            (Op.apply d (use a))
            { run_split =
                fun p k ->
                  lam ~name:"h" (S.lolli ps qs) rs
                    { run_lam =
                        fun h ->
                          app (use k)
                            (app (use h) (use p) (UL (UR U0)))
                            (UR (UR (UL U0))) } }
            (UL U0) }

let capture_of_resume
    (type p qt r) (pg : p Ground.t) (qs : qt S.t) (rg : r Ground.t) =
  let ps = Ground.to_s pg and rs = Ground.to_s rg in
  let yt = S.tensor ps (S.lolli qs rs) in
  let d = capture pg qs rg in
  lam ~name:"pk" yt yt
    { run_lam =
        fun pk ->
          Op.apply d
            (lam ~name:"h" (S.lolli ps qs) rs
               { run_lam =
                   fun h ->
                     let_tensor ~left_name:"p" ~right_name:"k" ps
                       (S.lolli qs rs) (use pk)
                       { run_split =
                           fun p k ->
                             app (use k)
                               (app (use h) (use p) (UR (UL U0)))
                               (UR (UL (UR U0))) }
                       (UR (UL U0)) }) }

(* the sealed identity lambda at a type: the oracle both laws must equal *)
let identity_at (type a) (ty : a S.t) : (empty, (a, a) lolli) term =
  lam ~name:"v" ty ty { run_lam = fun v -> use v }

let law_x pg qs rg = S.lolli (S.lolli (Ground.to_s pg) qs) (Ground.to_s rg)
let law_y pg qs rg = S.tensor (Ground.to_s pg) (S.lolli qs (Ground.to_s rg))

(* ------------------------------------------------------------------ *)
(* Concrete providers (sealed, open in their context variable)          *)
(* ------------------------------------------------------------------ *)

(* u = λz. let (z1,a1) = CX(z,a) in (H z1, λw. let (a2,w1) = CX(a1,w) in (S w1, a2))
   : q ⊸ (q ⊗ (q ⊸ (q ⊗ q))), the correlated higher-order extra *)
let k_ty = S.lolli q qq
let coherent_u_ty = S.lolli q (S.tensor q k_ty)

let coherent_provider a =
  lam ~name:"z" q (S.tensor q k_ty)
    { run_lam =
        fun z ->
          let_tensor ~left_name:"z1" ~right_name:"a1" q q
            (Op.apply Op.cx (pair (use z) (use a) (UL (UR U0))))
            { run_split =
                fun z1 a1 ->
                  pair (Op.apply Op.h (use z1))
                    (lam ~name:"w" q qq
                       { run_lam =
                           fun w ->
                             let_tensor ~left_name:"a2" ~right_name:"w1" q q
                               (Op.apply Op.cx
                                  (pair (use a1) (use w) (UR (UL U0))))
                               { run_split =
                                   fun a2 w1 ->
                                     pair (Op.apply Op.s (use w1)) (use a2)
                                       (UR (UL U0)) }
                               (UL (UL U0)) })
                    (UL (UR U0)) }
            (UL (UL U0)) }

(* the dependent e2 pair (inputs x, y, z; oracle DEPENDENT_FORWARD):
   u(a) = let (b,k) = CX(H a, y) in (S b, k)
   v(a) = let (b,k) = CX(a, z)   in (H b, S k) *)
let data_u_ty = S.lolli q qq

let dependent_u y =
  lam ~name:"a" q qq
    { run_lam =
        fun a ->
          let_tensor ~left_name:"b" ~right_name:"k" q q
            (Op.apply Op.cx (pair (Op.apply Op.h (use a)) (use y) (UL (UR U0))))
            { run_split =
                fun b k -> pair (Op.apply Op.s (use b)) (use k) (UL (UR U0)) }
            (UL (UL U0)) }

let dependent_v z =
  lam ~name:"a" q qq
    { run_lam =
        fun a ->
          let_tensor ~left_name:"b" ~right_name:"k" q q
            (Op.apply Op.cx (pair (use a) (use z) (UL (UR U0))))
            { run_split =
                fun b k ->
                  pair (Op.apply Op.h (use b)) (Op.apply Op.s (use k))
                    (UL (UR U0)) }
            (UL (UL U0)) }

(* a gate provider λa. (G a, y): the extra is the context line itself *)
let gate_provider g y =
  lam ~name:"a" q qq
    { run_lam = fun a -> pair (Op.apply g (use a)) (use y) (UL (UR U0)) }

(* the higher-order B pair (inputs x, y, z; oracle HIGHER_B):
   u(a) = let (b,k) = CX(a, y) in (T b, k)
   v(a) = let (b,k) = CX(a, z) in (λh. H (h (S b)), k) *)
let b2_ty = S.lolli qq_l q
let higher_v_ty = S.lolli q (S.tensor b2_ty q)

let higher_u y =
  lam ~name:"a" q qq
    { run_lam =
        fun a ->
          let_tensor ~left_name:"b" ~right_name:"k" q q
            (Op.apply Op.cx (pair (use a) (use y) (UL (UR U0))))
            { run_split =
                fun b k -> pair (Op.apply Op.t (use b)) (use k) (UL (UR U0)) }
            (UL (UL U0)) }

let higher_v z =
  lam ~name:"a" q (S.tensor b2_ty q)
    { run_lam =
        fun a ->
          let_tensor ~left_name:"b" ~right_name:"k" q q
            (Op.apply Op.cx (pair (use a) (use z) (UL (UR U0))))
            { run_split =
                fun b k ->
                  pair
                    (lam ~name:"h" qq_l q
                       { run_lam =
                           fun h ->
                             Op.apply Op.h
                               (app (use h) (Op.apply Op.s (use b))
                                  (UL (UR U0))) })
                    (use k) (UL (UR U0)) }
            (UL (UL U0)) }

(* ------------------------------------------------------------------ *)
(* Surface programs (the acceptance pack's Source fixtures)             *)
(* ------------------------------------------------------------------ *)

let%source coherent
    (u : (q, (q, (q, (q, q) tensor) lolli) tensor) lolli)
    (tag : qbool) (input : q) (later : q) =
  let ((tag_out, answer), k) = split (
    let%handle f = u in
    case tag ~zero:(f input) ~one_:(z (f input))
  ) in
  let (s, aout) = split (k later) in
  ((tag_out, answer), (s, aout))

let%source coherent_phase
    (u : (q, (q, (q, (q, q) tensor) lolli) tensor) lolli)
    (tag : qbool) (input : q) (later : q) =
  let ((tag_out, answer), k) = split (
    let%handle f = u in
    case tag ~zero:(f input) ~one_:(z (x (z (x (f input)))))
  ) in
  let (s, aout) = split (k later) in
  ((tag_out, answer), (s, aout))

(* the argument prepared before the binders the case reads: CX(tag, input)
   as the coherent case  case tag ~zero:input ~one_:(x input) *)
let%source coherent_prepared
    (u : (q, (q, (q, (q, q) tensor) lolli) tensor) lolli)
    (tag : qbool) (input : q) (later : q) =
  let (tag1, input1) = split (case tag ~zero:input ~one_:(x input)) in
  let ((tag_out, answer), k) = split (
    let%handle f = u in
    case tag1 ~zero:(f input1) ~one_:(z (f input1))
  ) in
  let (s, aout) = split (k later) in
  ((tag_out, answer), (s, aout))

(* H on the argument in the one arm only: a controlled preparation, then
   the one shared provider run *)
let%source coherent_h_one_arm
    (u : (q, (q, (q, (q, q) tensor) lolli) tensor) lolli)
    (tag : qbool) (input : q) (later : q) =
  let ((tag_out, answer), k) = split (
    let%handle f = u in
    case tag ~zero:(f input) ~one_:(f (h input))
  ) in
  let (s, aout) = split (k later) in
  ((tag_out, answer), (s, aout))

(* the named refusal: two handled interfaces in one shared case context *)
let%source coherent_two_interfaces
    (u : (q, (q, q) tensor) lolli) (v : (q, (q, q) tensor) lolli)
    (tag : qbool) (input : q) =
  let%handle f = u and g = v in
  case tag ~zero:(f (g input)) ~one_:(f (g input))

(* two interfaces called in opposite orders under the tag *)
let%source coherent_opposite
    (u : (q, (q, q) tensor) lolli) (v : (q, (q, q) tensor) lolli)
    (tag : qbool) (input : q) =
  let%handle f = u and g = v in
  case tag ~zero:(g (f input)) ~one_:(f (g input))

(* e1: the correlated higher-order K returned, split, then applied *)
let%source higher_k
    (u : (q, (q, (q, (q, q) tensor) lolli) tensor) lolli) (x : q) (t : q) =
  let (r, k) = split (let%handle f = u in s (f x)) in
  let (sv, aout) = split (k t) in
  (r, (sv, aout))

(* e2: dependent calls, both orders *)
let%source e2_forward
    (u : (q, (q, q) tensor) lolli) (v : (q, (q, q) tensor) lolli) (x : q) =
  let%handle f = u and g = v in
  g (f x)

let%source e2_reverse
    (u : (q, (q, q) tensor) lolli) (v : (q, (q, q) tensor) lolli) (x : q) =
  let%handle f = u and g = v in
  f (g x)

(* e3 with nested splitting and an intentional output reordering *)
let%source three_q
    (u : (q, (q, q) tensor) lolli) (v : (q, (q, q) tensor) lolli)
    (w : (q, (q, q) tensor) lolli) (input : q) =
  let (answer, ((ku, kv), kw)) = split (
    let%handle f = u and g = v and hh = w in
    hh (g (f input))
  ) in
  (answer, (kw, (kv, ku)))

(* (g input) f: f passed as a value, no visible call *)
let%source indirect
    (u : (q, (q, q) tensor) lolli)
    (v : (q, (((q, q) lolli, q) lolli, q) tensor) lolli)
    (input : q) =
  let%handle f = u and g = v in
  (g input) f

(* the polymorphic abstract client with generic B and K *)
let%source instrument
    (a : 'a Ground.t) (b : 'b S.t) (k : 'k S.t) (c : 'c Ground.t)
    (u : ('a, ('b, 'k) tensor) lolli)
    (client : (('a, 'b) lolli, 'c) lolli) =
  let%handle f = u in
  client f

let%source shadow (f : (q, (q, q) tensor) lolli) (input : q) =
  let%handle f = f in
  f input

(* ------------------------------------------------------------------ *)
(* Explicit descriptors (sealed): right-nested and nonliteral           *)
(* ------------------------------------------------------------------ *)

let f3_shape =
  Family.both (Family.port Ground.q q q)
    (Family.both (Family.port Ground.q q q) (Family.port Ground.q q q))

let f3_right_ty = S.tensor qq_l (S.tensor qq_l qq_l)

(* λ(x, (y1, (y2, y3))). run (both p (both p p)) ((u1, (u2, u3)),
   λ(f, (g, h)). h (g (f x)))  with u_i = λa. (G_i a, y_i)
   result C ⊗ (K1 ⊗ (K2 ⊗ K3)) in the descriptor's association *)
let right_nested_three =
  let data_ty = S.tensor q (S.tensor q qq) in
  lam ~name:"in" data_ty data_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"x" ~right_name:"ys" q (S.tensor q qq) (use inp)
            { run_split =
                fun x ys ->
                  let_tensor ~left_name:"y1" ~right_name:"y23" q qq (use ys)
                    { run_split =
                        fun y1 y23 ->
                          let_tensor ~left_name:"y2" ~right_name:"y3" q q
                            (use y23)
                            { run_split =
                                fun y2 y3 ->
                                  let providers =
                                    pair (gate_provider Op.h y1)
                                      (pair (gate_provider Op.s y2)
                                         (gate_provider Op.t y3) (UL (UR U0)))
                                      (UR (UR (UL U0)))
                                  in
                                  let client =
                                    lam ~name:"fs" f3_right_ty q
                                      { run_lam =
                                          fun fs ->
                                            let_tensor ~left_name:"f"
                                              ~right_name:"gh" qq_l
                                              (S.tensor qq_l qq_l) (use fs)
                                              { run_split =
                                                  fun f gh ->
                                                    let_tensor ~left_name:"g"
                                                      ~right_name:"h" qq_l qq_l
                                                      (use gh)
                                                      { run_split =
                                                          fun g h ->
                                                            app (use h)
                                                              (app (use g)
                                                                 (app (use f)
                                                                    (use x)
                                                                    (UL (UR U0)))
                                                                 (UL (UR (UR U0))))
                                                              (UR (UL (UR (UR U0)))) }
                                                      (UR (UL (UR U0))) }
                                              (UL (UR U0)) }
                                  in
                                  Op.apply (Family.run f3_shape ~result:Ground.q)
                                    (pair providers client
                                       (UL (UL (UL (UR U0))))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* a nonliteral provider bundle: the whole operand is one abstract tensor
   variable, projected once by typed eliminations; pure wiring *)
let f2_shape = Family.both (Family.port Ground.q q q) (Family.port Ground.q q q)

let nonliteral_bundle =
  let fam = Family.run f2_shape ~result:Ground.q in
  let dom = S.tensor (S.tensor data_u_ty data_u_ty)
      (S.lolli (S.tensor qq_l qq_l) q) in
  lam ~name:"d" dom (S.tensor q qq)
    { run_lam = fun d -> Op.apply fam (use d) }

(* ------------------------------------------------------------------ *)
(* Instantiations: closed data programs for the independent oracles     *)
(* ------------------------------------------------------------------ *)

let qqq = S.tensor q qq

(* [b, x, a, t] ↦ ((tag, answer), (s, aout)): the coherent programs with
   the correlated provider over a *)
let coherent_data prog =
  let in_ty = S.tensor qbool qqq in
  let out_ty = S.tensor (S.tensor qbool q) qq in
  lam ~name:"in" in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"b" ~right_name:"xat" qbool qqq (use inp)
            { run_split =
                fun b xat ->
                  let_tensor ~left_name:"x" ~right_name:"at" q qq (use xat)
                    { run_split =
                        fun x at ->
                          let_tensor ~left_name:"a" ~right_name:"t" q q (use at)
                            { run_split =
                                fun a t ->
                                  app
                                    (app
                                       (app
                                          (app prog (coherent_provider a) (UR U0))
                                          (use b) (UL (UR U0)))
                                       (use x) (UL (UR (UL U0))))
                                    (use t) (UL (UR (UL (UL U0)))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* [b, x, ku, kv] ↦ ((tag, answer), (ku', kv')): a two-interface program
   over gate providers λa. (G a, k) *)
let two_interface_data prog g1 g2 =
  let in_ty = S.tensor qbool qqq in
  let out_ty = S.tensor (S.tensor qbool q) qq in
  lam ~name:"in" in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"b" ~right_name:"xkk" qbool qqq (use inp)
            { run_split =
                fun b xkk ->
                  let_tensor ~left_name:"x" ~right_name:"kk" q qq (use xkk)
                    { run_split =
                        fun x kk ->
                          let_tensor ~left_name:"ku" ~right_name:"kv" q q (use kk)
                            { run_split =
                                fun ku kv ->
                                  app
                                    (app
                                       (app
                                          (app prog (gate_provider g1 ku) (UR U0))
                                          (gate_provider g2 kv) (UL (UR U0)))
                                       (use b) (UL (UL (UR U0))))
                                    (use x) (UL (UL (UR (UL U0)))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* [x, a, t] ↦ (r, (s, aout)) *)
let higher_k_data =
  lam ~name:"in" qqq qqq
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"x" ~right_name:"at" q qq (use inp)
            { run_split =
                fun x at ->
                  let_tensor ~left_name:"a" ~right_name:"t" q q (use at)
                    { run_split =
                        fun a t ->
                          app
                            (app (app higher_k (coherent_provider a) (UR U0))
                               (use x) (UL (UR U0)))
                            (use t) (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* the capture-derived e1 expression, the same data: let (p,k) = d(λf. S (f x))
   in let (b, extra) = u p in (k b, extra), then k' t as above *)
let higher_k_capture_data =
  lam ~name:"in" qqq qqq
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"x" ~right_name:"at" q qq (use inp)
            { run_split =
                fun x at ->
                  let_tensor ~left_name:"a" ~right_name:"t" q q (use at)
                    { run_split =
                        fun a t ->
                          let client =
                            lam ~name:"f" qq_l q
                              { run_lam =
                                  fun f ->
                                    Op.apply Op.s (app (use f) (use x) (UL (UR U0))) }
                          in
                          let handled =
                            let_tensor ~left_name:"p" ~right_name:"k" q qq_l
                              (Op.apply d_q client)
                              { run_split =
                                  fun p k ->
                                    let_tensor ~left_name:"b" ~right_name:"extra"
                                      q k_ty
                                      (app (coherent_provider a) (use p) (UR (UL U0)))
                                      { run_split =
                                          fun b extra ->
                                            pair (app (use k) (use b) (UR (UL U0)))
                                              (use extra) (UL (UR (UL U0))) }
                                      (UL (UR (UL U0))) }
                              (UR (UL U0))
                          in
                          let_tensor ~left_name:"r" ~right_name:"k2" q k_ty handled
                            { run_split =
                                fun r k2 ->
                                  let_tensor ~left_name:"sv" ~right_name:"aout" q q
                                    (app (use k2) (use t) (UL (UR U0)))
                                    { run_split =
                                        fun sv aout ->
                                          pair (use r)
                                            (pair (use sv) (use aout) (UL (UR U0)))
                                            (UR (UR (UL U0))) }
                                    (UR (UL (UL U0))) }
                            (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* [x, y, z] ↦ (c, (k1, k2)) for the dependent pair, both call orders *)
let e2_data prog =
  lam ~name:"in" qqq qqq
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"x" ~right_name:"yz" q qq (use inp)
            { run_split =
                fun x yz ->
                  let_tensor ~left_name:"y" ~right_name:"z" q q (use yz)
                    { run_split =
                        fun y z ->
                          app
                            (app (app prog (dependent_u y) (UR U0))
                               (dependent_v z) (UL (UR U0)))
                            (use x) (UL (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* [x, y, z] ↦ (c, (k_f, k_g)) for (g x) f *)
let indirect_data =
  lam ~name:"in" qqq qqq
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"x" ~right_name:"yz" q qq (use inp)
            { run_split =
                fun x yz ->
                  let_tensor ~left_name:"y" ~right_name:"z" q q (use yz)
                    { run_split =
                        fun y z ->
                          app
                            (app (app indirect (higher_u y) (UR U0))
                               (higher_v z) (UL (UR U0)))
                            (use x) (UL (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* [x, y1, y2, y3] ↦ (answer, (k3, (k2, k1))) for the left-comb e3 *)
let three_data =
  let data_ty = S.tensor q (S.tensor q qq) in
  lam ~name:"in" data_ty data_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"x" ~right_name:"ys" q (S.tensor q qq) (use inp)
            { run_split =
                fun x ys ->
                  let_tensor ~left_name:"y1" ~right_name:"y23" q qq (use ys)
                    { run_split =
                        fun y1 y23 ->
                          let_tensor ~left_name:"y2" ~right_name:"y3" q q (use y23)
                            { run_split =
                                fun y2 y3 ->
                                  app
                                    (app
                                       (app
                                          (app three_q (gate_provider Op.h y1) (UR U0))
                                          (gate_provider Op.s y2) (UR (UL U0)))
                                       (gate_provider Op.t y3) (UL (UR (UL U0))))
                                    (use x) (UL (UL (UL (UR U0)))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* the polymorphic client at arrow-valued B and K: abstract, pure wiring *)
let instrument_arrows = instrument Ground.q qq_l qq_l Ground.q

(* ------------------------------------------------------------------ *)
(* The common boundary contract (cut-lowering repair, 2026-12-08)       *)
(* ------------------------------------------------------------------ *)

(* the D3 family with an abstract provider and client, H on the answer:
   the ports the family consumed leave its boundary with their padded
   codes, so both polarities count 144 states *)
let%source d3_family
    (u : (D3.t, (q, q) tensor) lolli) (g : ((D3.t, q) lolli, q) lolli) =
  let%handle f = u in
  h (g f)

(* two higher-order extras consumed after the case: f applies H with extra
   X, g applies Z with extra S; arms g (f x) and f (g x); the extras act on
   later inputs.  [tag, input, later1, later2] ↦ diag(ZH, HZ) ⊗ X ⊗ S *)
let%source two_extras
    (u : (q, (q, (q, q) lolli) tensor) lolli)
    (v : (q, (q, (q, q) lolli) tensor) lolli)
    (tag : qbool) (input : q) (later1 : q) (later2 : q) =
  let ((tag_out, answer), (kf, kg)) = split (
    let%handle f = u and g = v in
    case tag ~zero:(g (f input)) ~one_:(f (g input))
  ) in
  ((tag_out, answer), (kf later1, kg later2))

(* a provider λa. (G a, λt. K t): a gate on the answer and a lambda extra *)
let lambda_provider g k =
  lam ~name:"a" q (S.tensor q qq_l)
    { run_lam =
        fun a ->
          pair (Op.apply g (use a))
            (lam ~name:"t" q q { run_lam = fun t -> Op.apply k (use t) })
            (UL U0) }

let two_extras_data =
  let in_ty = S.tensor qbool qqq in
  let out_ty = S.tensor (S.tensor qbool q) qq in
  lam ~name:"in" in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"tag" ~right_name:"rest" qbool qqq (use inp)
            { run_split =
                fun tag rest ->
                  let_tensor ~left_name:"input" ~right_name:"rest2" q qq (use rest)
                    { run_split =
                        fun input rest2 ->
                          let_tensor ~left_name:"later1" ~right_name:"later2" q q
                            (use rest2)
                            { run_split =
                                fun later1 later2 ->
                                  app
                                    (app
                                       (app
                                          (app
                                             (app
                                                (app two_extras
                                                   (lambda_provider Op.h Op.x) U0)
                                                (lambda_provider Op.z Op.s) U0)
                                             (use tag) (UR U0))
                                          (use input) (UR (UL U0)))
                                       (use later1) (UR (UL (UL U0))))
                                    (use later2) (UL (UR (UL (UL U0)))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* the extra leaves the case unapplied: the family's result is C ⊗ K with
   K the value's own [in | out] carrier beside the coherent case *)
let%source escaping_extra
    (u : (q, (q, (q, q) lolli) tensor) lolli) (tag : qbool) (x1 : q) (y1 : q) =
  let%handle f = u in
  case tag ~zero:(f x1, y1) ~one_:(f y1, x1)

(* [tag, x1, y1] ↦ ((tag, (answer, other)), λt. S t) with u = λz. (H z, λt. S t) *)
let escaping_data =
  let in_ty = S.tensor qbool qq in
  let out_ty = S.tensor (S.tensor qbool qq) qq_l in
  lam ~name:"in" in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"tag" ~right_name:"rest" qbool qq (use inp)
            { run_split =
                fun tag rest ->
                  let_tensor ~left_name:"x1" ~right_name:"y1" q q (use rest)
                    { run_split =
                        fun x1 y1 ->
                          app
                            (app
                               (app (app escaping_extra (lambda_provider Op.h Op.s) U0)
                                  (use tag) (UR U0))
                               (use x1) (UR (UL U0)))
                            (use y1) (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* the reference for escaping_data without the family: the coherent case
   over H beside the eager lambda value λt. S t *)
let%source escaping_reference (tag : qbool) (x1 : q) (y1 : q) =
  case tag ~zero:(h x1, y1) ~one_:(h y1, x1)

let escaping_reference_data =
  let in_ty = S.tensor qbool qq in
  let out_ty = S.tensor (S.tensor qbool qq) qq_l in
  lam ~name:"in" in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"tag" ~right_name:"rest" qbool qq (use inp)
            { run_split =
                fun tag rest ->
                  let_tensor ~left_name:"x1" ~right_name:"y1" q q (use rest)
                    { run_split =
                        fun x1 y1 ->
                          pair
                            (app
                               (app (app escaping_reference (use tag) (UR U0))
                                  (use x1) (UR (UL U0)))
                               (use y1) (UL (UR (UL U0))))
                            (lam ~name:"t" q q { run_lam = fun t -> Op.apply Op.s (use t) })
                            (UL (UL (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* a capture inside the handler, calling the enclosing interface:
   let%handle f = u in let (p, k) = d(λh. f (h x)) in k p   (sealed: the
   captured computation is a lambda over the interface) and its reference
   let%handle f = u in f x *)
let family_q = Family.port Ground.q q q

let capture_in_handler =
  lam ~name:"u" data_u_ty (S.lolli q qq)
    { run_lam =
        fun u ->
          lam ~name:"x" q qq
            { run_lam =
                fun x ->
                  let client =
                    lam ~name:"f" qq_l q
                      { run_lam =
                          fun f ->
                            let captured =
                              lam ~name:"h" qq_l q
                                { run_lam =
                                    fun h ->
                                      app (use f)
                                        (app (use h) (use x) (UL (UR U0)))
                                        (UR (UL (UR U0))) }
                            in
                            let_tensor ~left_name:"p" ~right_name:"k" q qq_l
                              (Op.apply d_q captured)
                              { run_split =
                                  fun p k -> app (use k) (use p) (UR (UL U0)) }
                              (UL (UL U0)) }
                  in
                  Op.apply (Family.run family_q ~result:Ground.q)
                    (pair (use u) client (UR (UL U0))) } }

let direct_in_handler =
  lam ~name:"u" data_u_ty (S.lolli q qq)
    { run_lam =
        fun u ->
          lam ~name:"x" q qq
            { run_lam =
                fun x ->
                  let client =
                    lam ~name:"f" qq_l q
                      { run_lam = fun f -> app (use f) (use x) (UL (UR U0)) }
                  in
                  Op.apply (Family.run family_q ~result:Ground.q)
                    (pair (use u) client (UR (UL U0))) } }

(* the extra handed to an abstract head after the case: r k pairs r's
   domain slot with the extra's computation inside each alternative *)
let%source escaping_to_head
    (u : (q, (q, (q, q) lolli) tensor) lolli) (r : ((q, q) lolli, q) lolli)
    (tag : qbool) (x1 : q) (y1 : q) =
  let (c, k) = split (
    let%handle f = u in
    case tag ~zero:(f x1, y1) ~one_:(f y1, x1)
  ) in
  (c, r k)

let r_ty = S.lolli qq_l q

(* [r, tag, x1, y1] ↦ ((tag, (answer, other)), r (λt. S t)) *)
let escaping_to_head_data =
  let in_ty = S.tensor r_ty (S.tensor qbool qq) in
  let out_ty = S.tensor (S.tensor qbool qq) q in
  lam ~name:"in" in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"r" ~right_name:"rest" r_ty (S.tensor qbool qq) (use inp)
            { run_split =
                fun r rest ->
                  let_tensor ~left_name:"tag" ~right_name:"rest2" qbool qq (use rest)
                    { run_split =
                        fun tag rest2 ->
                          let_tensor ~left_name:"x1" ~right_name:"y1" q q (use rest2)
                            { run_split =
                                fun x1 y1 ->
                                  app
                                    (app
                                       (app
                                          (app
                                             (app escaping_to_head
                                                (lambda_provider Op.h Op.s) U0)
                                             (use r) (UR U0))
                                          (use tag) (UR (UL U0)))
                                       (use x1) (UR (UL (UL U0))))
                                    (use y1) (UL (UR (UL (UL U0)))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* its reference: the coherent case over H beside r applied to the eager
   lambda value λt. S t *)
let escaping_to_head_reference =
  let in_ty = S.tensor r_ty (S.tensor qbool qq) in
  let out_ty = S.tensor (S.tensor qbool qq) q in
  lam ~name:"in" in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"r" ~right_name:"rest" r_ty (S.tensor qbool qq) (use inp)
            { run_split =
                fun r rest ->
                  let_tensor ~left_name:"tag" ~right_name:"rest2" qbool qq (use rest)
                    { run_split =
                        fun tag rest2 ->
                          let_tensor ~left_name:"x1" ~right_name:"y1" q q (use rest2)
                            { run_split =
                                fun x1 y1 ->
                                  pair
                                    (app
                                       (app (app escaping_reference (use tag) (UR U0))
                                          (use x1) (UR (UL U0)))
                                       (use y1) (UL (UR (UL U0))))
                                    (app (use r)
                                       (lam ~name:"t" q q
                                          { run_lam = fun t -> Op.apply Op.s (use t) })
                                       (UL U0))
                                    (UL (UL (UL (UR U0)))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* ------------------------------------------------------------------ *)
(* Composition review: a callable extra through its consumer's          *)
(* derivation; a capture over two dependent enclosing providers         *)
(* ------------------------------------------------------------------ *)

(* the first case's extra used in both alternatives of a second case *)
let%source extra_through_second_case
    (u : (q, (q, (q, q) lolli) tensor) lolli)
    (tag : qbool) (x1 : q) (y1 : q) (tag2 : qbool) (w : q) =
  let (c, k) = split (
    let%handle f = u in
    case tag ~zero:(f x1, y1) ~one_:(f y1, x1)
  ) in
  (c, case tag2 ~zero:(k w) ~one_:(k w))

let%source s_both_arms (tag2 : qbool) (w : q) =
  case tag2 ~zero:(s w) ~one_:(s w)

let second_case_in_ty = S.tensor qbool (S.tensor q (S.tensor q (S.tensor qbool q)))
let second_case_out_ty = S.tensor (S.tensor qbool qq) (S.tensor qbool q)

(* [tag, x1, y1, tag2, w] ↦ ((tag, (answer, other)), (tag2, S w)) *)
let extra_through_second_case_data =
  lam ~name:"in" second_case_in_ty second_case_out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"tag" ~right_name:"rest" qbool
            (S.tensor q (S.tensor q (S.tensor qbool q))) (use inp)
            { run_split =
                fun tag rest ->
                  let_tensor ~left_name:"x1" ~right_name:"rest2" q
                    (S.tensor q (S.tensor qbool q)) (use rest)
                    { run_split =
                        fun x1 rest2 ->
                          let_tensor ~left_name:"y1" ~right_name:"rest3" q
                            (S.tensor qbool q) (use rest2)
                            { run_split =
                                fun y1 rest3 ->
                                  let_tensor ~left_name:"tag2" ~right_name:"w" qbool q
                                    (use rest3)
                                    { run_split =
                                        fun tag2 w ->
                                          app
                                            (app
                                               (app
                                                  (app
                                                     (app
                                                        (app extra_through_second_case
                                                           (lambda_provider Op.h Op.s) U0)
                                                        (use tag) (UR U0))
                                                     (use x1) (UR (UL U0)))
                                                  (use y1) (UR (UL (UL U0))))
                                               (use tag2) (UR (UL (UL (UL U0)))))
                                            (use w) (UL (UR (UL (UL (UL U0))))) }
                                    (UR (UL (UR (UR U0)))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

let extra_through_second_case_reference =
  lam ~name:"in" second_case_in_ty second_case_out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"tag" ~right_name:"rest" qbool
            (S.tensor q (S.tensor q (S.tensor qbool q))) (use inp)
            { run_split =
                fun tag rest ->
                  let_tensor ~left_name:"x1" ~right_name:"rest2" q
                    (S.tensor q (S.tensor qbool q)) (use rest)
                    { run_split =
                        fun x1 rest2 ->
                          let_tensor ~left_name:"y1" ~right_name:"rest3" q
                            (S.tensor qbool q) (use rest2)
                            { run_split =
                                fun y1 rest3 ->
                                  let_tensor ~left_name:"tag2" ~right_name:"w" qbool q
                                    (use rest3)
                                    { run_split =
                                        fun tag2 w ->
                                          pair
                                            (app
                                               (app (app escaping_reference (use tag) (UR U0))
                                                  (use x1) (UR (UL U0)))
                                               (use y1) (UR (UL (UL U0))))
                                            (app (app s_both_arms (use tag2) (UR U0))
                                               (use w) (UL (UR U0)))
                                            (UR (UR (UL (UL (UL U0))))) }
                                    (UR (UL (UR (UR U0)))) }
                            (UR (UL (UR U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* the extra applied to the case's own answer *)
let%source extra_on_the_answer
    (u : (q, (q, (q, q) lolli) tensor) lolli) (tag : qbool) (x1 : q) (y1 : q) =
  let ((tag_out, (answer, other)), k) = split (
    let%handle f = u in
    case tag ~zero:(f x1, y1) ~one_:(f y1, x1)
  ) in
  (tag_out, (k answer, other))

let%source hs_reference (tag : qbool) (x1 : q) (y1 : q) =
  case tag ~zero:(s (h x1), y1) ~one_:(s (h y1), x1)

let three_in_ty = S.tensor qbool qq

let extra_on_the_answer_data =
  lam ~name:"in" three_in_ty three_in_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"tag" ~right_name:"rest" qbool qq (use inp)
            { run_split =
                fun tag rest ->
                  let_tensor ~left_name:"x1" ~right_name:"y1" q q (use rest)
                    { run_split =
                        fun x1 y1 ->
                          app
                            (app
                               (app (app extra_on_the_answer (lambda_provider Op.h Op.s) U0)
                                  (use tag) (UR U0))
                               (use x1) (UR (UL U0)))
                            (use y1) (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

let extra_on_the_answer_reference =
  lam ~name:"in" three_in_ty three_in_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"tag" ~right_name:"rest" qbool qq (use inp)
            { run_split =
                fun tag rest ->
                  let_tensor ~left_name:"x1" ~right_name:"y1" q q (use rest)
                    { run_split =
                        fun x1 y1 ->
                          app
                            (app (app hs_reference (use tag) (UR U0))
                               (use x1) (UR (UL U0)))
                            (use y1) (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* a capture over two dependent enclosing providers:
   let%handle f = u and g = v in let (p, k) = d(λh. g (f (h x))) in k p
   and its reference  let%handle f = u and g = v in g (f x)  over the gate
   providers λa. (H a, ku), λa. (S a, kv): [x, ku, kv] ↦ (S H x, (ku, kv)) *)
let capture_two_providers =
  lam ~name:"in" qqq qqq
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"x" ~right_name:"kus" q qq (use inp)
            { run_split =
                fun x kus ->
                  let_tensor ~left_name:"ku" ~right_name:"kv" q q (use kus)
                    { run_split =
                        fun ku kv ->
                          let client =
                            lam ~name:"fs" (S.tensor qq_l qq_l) q
                              { run_lam =
                                  fun fs ->
                                    let_tensor ~left_name:"f" ~right_name:"g" qq_l qq_l
                                      (use fs)
                                      { run_split =
                                          fun f g ->
                                            let captured =
                                              lam ~name:"h" qq_l q
                                                { run_lam =
                                                    fun h ->
                                                      app (use g)
                                                        (app (use f)
                                                           (app (use h) (use x)
                                                              (UL (UR U0)))
                                                           (UR (UL (UR U0))))
                                                        (UR (UR (UL (UR U0)))) }
                                            in
                                            let_tensor ~left_name:"p" ~right_name:"k"
                                              q qq_l (Op.apply d_q captured)
                                              { run_split =
                                                  fun p k ->
                                                    app (use k) (use p) (UR (UL U0)) }
                                              (UL (UL (UL U0))) }
                                      (UL (UR U0)) }
                          in
                          Op.apply (Family.run f2_shape ~result:Ground.q)
                            (pair
                               (pair (gate_provider Op.h ku) (gate_provider Op.s kv)
                                  (UL (UR U0)))
                               client (UL (UL (UR U0)))) }
                    (UR (UL U0)) }
            (UL U0) }

let direct_two_providers =
  lam ~name:"in" qqq qqq
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"x" ~right_name:"kus" q qq (use inp)
            { run_split =
                fun x kus ->
                  let_tensor ~left_name:"ku" ~right_name:"kv" q q (use kus)
                    { run_split =
                        fun ku kv ->
                          let client =
                            lam ~name:"fs" (S.tensor qq_l qq_l) q
                              { run_lam =
                                  fun fs ->
                                    let_tensor ~left_name:"f" ~right_name:"g" qq_l qq_l
                                      (use fs)
                                      { run_split =
                                          fun f g ->
                                            app (use g)
                                              (app (use f) (use x) (UL (UR U0)))
                                              (UR (UL (UR U0))) }
                                      (UL (UR U0)) }
                          in
                          Op.apply (Family.run f2_shape ~result:Ground.q)
                            (pair
                               (pair (gate_provider Op.h ku) (gate_provider Op.s kv)
                                  (UL (UR U0)))
                               client (UL (UL (UR U0)))) }
                    (UR (UL U0)) }
            (UL U0) }

(* ------------------------------------------------------------------ *)
(* Cut closure: the returned tag consumed by the extra; two extras into  *)
(* one cut                                                              *)
(* ------------------------------------------------------------------ *)

(* k : qbool ⊸ qbool flips the returned tag after the selection *)
let%source use_extra_on_tag
    (u : (q, (q, (qbool, qbool) lolli) tensor) lolli)
    (b : qbool) (x : q) (y : q) =
  let ((b_out, xy), k) = split (
    let%handle f = u in
    case b ~zero:(f x, y) ~one_:(f y, x)
  ) in
  (k b_out, xy)

(* u z = (H z, not_bool) *)
let tag_provider =
  lam ~name:"z" q (S.tensor q (S.lolli qbool qbool))
    { run_lam =
        fun z ->
          pair (Op.apply Op.h (use z)) (Op.value Op.not_bool) (UL U0) }

let%source tag_flip_reference (b : qbool) (x : q) (y : q) =
  let (b_out, xy) = split (case b ~zero:(h x, y) ~one_:(h y, x)) in
  (not_bool b_out, xy)

let use_extra_on_tag_data =
  lam ~name:"in" three_in_ty three_in_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"b" ~right_name:"rest" qbool qq (use inp)
            { run_split =
                fun b rest ->
                  let_tensor ~left_name:"x" ~right_name:"y" q q (use rest)
                    { run_split =
                        fun x y ->
                          app
                            (app
                               (app (app use_extra_on_tag tag_provider U0)
                                  (use b) (UR U0))
                               (use x) (UR (UL U0)))
                            (use y) (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

let tag_flip_reference_data =
  lam ~name:"in" three_in_ty three_in_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"b" ~right_name:"rest" qbool qq (use inp)
            { run_split =
                fun b rest ->
                  let_tensor ~left_name:"x" ~right_name:"y" q q (use rest)
                    { run_split =
                        fun x y ->
                          app
                            (app (app tag_flip_reference (use b) (UR U0))
                               (use x) (UR (UL U0)))
                            (use y) (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

(* two extras feeding one later computation: kg (kf w) *)
let%source two_extras_one_cut
    (u : (q, (q, (q, q) lolli) tensor) lolli)
    (v : (q, (q, (q, q) lolli) tensor) lolli)
    (b : qbool) (x : q) (w : q) =
  let ((b_out, answer), (kf, kg)) = split (
    let%handle f = u and g = v in
    case b ~zero:(g (f x)) ~one_:(f (g x))
  ) in
  ((b_out, answer), kg (kf w))

let%source two_extras_one_cut_reference (b : qbool) (inp : q) (w : q) =
  (case b ~zero:(z (h inp)) ~one_:(h (z inp)), s (x w))

let two_extras_one_cut_data =
  let out_ty = S.tensor (S.tensor qbool q) q in
  lam ~name:"in" three_in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"b" ~right_name:"rest" qbool qq (use inp)
            { run_split =
                fun b rest ->
                  let_tensor ~left_name:"x" ~right_name:"w" q q (use rest)
                    { run_split =
                        fun x w ->
                          app
                            (app
                               (app
                                  (app (app two_extras_one_cut (lambda_provider Op.h Op.x) U0)
                                     (lambda_provider Op.z Op.s) U0)
                                  (use b) (UR U0))
                               (use x) (UR (UL U0)))
                            (use w) (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }

let two_extras_one_cut_reference_data =
  let out_ty = S.tensor (S.tensor qbool q) q in
  lam ~name:"in" three_in_ty out_ty
    { run_lam =
        fun inp ->
          let_tensor ~left_name:"b" ~right_name:"rest" qbool qq (use inp)
            { run_split =
                fun b rest ->
                  let_tensor ~left_name:"x" ~right_name:"w" q q (use rest)
                    { run_split =
                        fun x w ->
                          app
                            (app (app two_extras_one_cut_reference (use b) (UR U0))
                               (use x) (UR (UL U0)))
                            (use w) (UL (UR (UL U0))) }
                    (UR (UL U0)) }
            (UL U0) }


(* ------------------------------------------------------------------ *)
(* Coherent case: one scoped import of enclosing interfaces              *)
(* (architect's regressions, 2026-12-08)                                 *)
(* ------------------------------------------------------------------ *)

(* the two Source programs of the coherent-case import regressions (the
   PPX extension is interpreted at top level only) *)
let%source cc_inner
    (v : (q, (q, (q, q) lolli) tensor) lolli)
    (tag : qbool) (x0 : q) (y0 : q) (later : q) =
  let (ans, k) = split (
    let%handle g = v in
    case tag ~zero:((g x0), y0) ~one_:((g y0), x0)
  ) in (ans, k later)
let%source cc_outer
    (u : (q, (q, q) tensor) lolli)
    (body : ((q, q) lolli, (qbool, (q, (q, (q, ((qbool, (q, q) tensor) tensor, q) tensor) lolli) lolli) lolli) lolli) lolli)
    (tag : qbool) (x0 : q) (y0 : q) (later : q) =
  let%handle f = u in body f tag x0 y0 later

module Coherent_cases = struct
  (* capture inside a handler: the continuation k = d(λh. f (h x)) owes
     the call of the enclosing interface f, whose provider reads ku; the
     coherent case applies k on different inputs in its arms.
     [b, x, y, ku] ↦ [b, H(selected), other, ku] *)
  (* Compile with Granthi's production Source PPX, then pass "capture" or
     "nested" to emit that closed Source regression through the real bridge. *)

  let qq = S.tensor q q
  let qqq = S.tensor q qq
  let qfun = S.lolli q q
  let cg = Ground.tensor Ground.qbool (Ground.tensor Ground.q Ground.q)
  let c = Ground.to_s cg
  let d = capture Ground.q q Ground.q
  let family = Family.run (Family.port Ground.q q q) ~result:cg
  let capture_term =
    lam ~name:"in" (S.tensor qbool qqq) (S.tensor c q)
      {run_lam=fun inp ->
        let_tensor ~left_name:"b" ~right_name:"rest" qbool qqq (use inp)
          {run_split=fun b rest ->
            let_tensor ~left_name:"x" ~right_name:"rest2" q qq (use rest)
              {run_split=fun x rest2 ->
                let_tensor ~left_name:"y" ~right_name:"ku" q q (use rest2)
                  {run_split=fun y ku ->
                    let prov = lam ~name:"z" q qq
                      {run_lam=fun z -> pair (Op.apply Op.h (use z)) (use ku) (UL (UR U0))} in
                    let client = lam ~name:"f" qfun c
                      {run_lam=fun f ->
                        let captured = lam ~name:"h" qfun q
                          {run_lam=fun h ->
                            app (use f) (app (use h) (use x) (UL (UR U0)))
                              (UR (UL (UR U0)))} in
                        let_tensor ~left_name:"p" ~right_name:"k" q qfun (Op.apply d captured)
                          {run_split=fun p k ->
                            case_bool ~result:(Ground.to_p (Ground.tensor Ground.q Ground.q))
                              ~scrutinee:(use b)
                              ~zero:(pair (app (use k) (use p) (UR (UL U0))) (use y) (UL (UL (UR U0))))
                              ~one_:(pair (app (use k) (use y) (UL (UR U0))) (use p) (UR (UL (UL U0))))
                              ~using:(UR (UR (UR (UL U0))))}
                          (UL (UR (UL (UR U0))))} in
                    Op.apply family (pair prov client (UR (UL (UR (UR U0)))))}
                  (UR (UL (UR U0)))}
              (UR (UL U0))}
          (UL U0)}

  let qq = S.tensor q q
  let answer = S.tensor (S.tensor qbool qq) q
  let arr = S.lolli q q
  let shape t = S.lolli qbool (S.lolli q (S.lolli q (S.lolli q t)))
  let inner_body =
    lam ~name:"f_keep" arr (shape answer)
      { run_lam = fun f ->
        let provider =
          lam ~name:"g_input" q (S.tensor q arr)
            { run_lam = fun z ->
              pair (Op.apply Op.h (use z))
                (lam ~name:"g_later" q q
                  { run_lam = fun t -> app (use f) (use t) (UR (UL U0)) })
                (UL (UR U0)) }
        in app cc_inner provider (UR U0) }
  let curried =
    lam ~name:"ku" q (shape (S.tensor answer q))
      { run_lam = fun ku ->
        let provider =
          lam ~name:"f_input" q qq
            { run_lam = fun z ->
              pair (Op.apply Op.s (use z)) (use ku) (UL (UR U0)) }
        in app (app cc_outer provider (UR U0)) inner_body (UL U0) }

  let yw = S.tensor q q
  let xyw = S.tensor q yw
  let bxyw = S.tensor qbool xyw

  (* Give the regression an explicit [ku, b, x, y, w] input carrier. *)
  let nested_term =
    lam ~name:"in" (S.tensor q bxyw) (S.tensor answer q)
      { run_lam = fun inp ->
          let_tensor ~left_name:"ku" ~right_name:"bxyw" q bxyw (use inp)
            { run_split = fun ku rest ->
                let_tensor ~left_name:"b" ~right_name:"xyw" qbool xyw (use rest)
                  { run_split = fun b rest ->
                      let_tensor ~left_name:"x" ~right_name:"yw" q yw (use rest)
                        { run_split = fun x rest ->
                            let_tensor ~left_name:"y" ~right_name:"w" q q (use rest)
                              { run_split = fun y w ->
                                  let with_ku = app curried (use ku) (UR U0) in
                                  let with_b = app with_ku (use b) (UR (UL U0)) in
                                  let with_x = app with_b (use x) (UR (UL (UL U0))) in
                                  let with_y = app with_x (use y) (UR (UL (UL (UL U0)))) in
                                  app with_y (use w) (UL (UR (UL (UL (UL U0))))) }
                              (UR (UL (UR (UR U0)))) }
                        (UR (UL (UR U0))) }
                  (UR (UL U0)) }
            (UL U0) }


  (* nested family returning λt. f t, applied after the case: the owed
     call of the enclosing f (provider u = λz. (S z, ku)) travels through
     the join and is discharged when the extra is applied to w.
     [ku, b, x, y, w] ↦ [b, H(selected), other, S(w), ku] *)
end

(* ------------------------------------------------------------------ *)
(* Review of the reference lowering (architect, 2026-12-09): the typed  *)
(* case occurrence, the arm partition, and issued frames through        *)
(* composition and the join                                             *)
(* ------------------------------------------------------------------ *)

module Review_1036045 = struct
  let fn = S.lolli q q

  (* the neutral capture of y: d(λh. h y) resumed at once *)
  let neutral y =
    let operand = lam ~name:"h" fn q
      { run_lam = fun h -> app (use h) (use y) (UL (UR U0)) } in
    let_tensor q fn (Op.apply (capture Ground.q q Ground.q) operand)
      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) }
      (UL U0)

  (* Two consecutive cases selecting on the same line at two decision
     occurrences: tag 1 applies H then S in the first case, tag 0 applies
     H in the second. The data action is diag(H, S H). *)
  let two_cases capture_enabled =
    let out = S.tensor qbool q in
    lam ~name:"b" qbool (S.lolli q out)
      { run_lam = fun b ->
        lam ~name:"x" q out
          { run_lam = fun x ->
            let first = case_bool ~result:P.q ~scrutinee:(use b)
              ~zero:(if capture_enabled then neutral x else use x)
              ~one_:(Op.apply Op.s (Op.apply Op.h (use x)))
              ~using:(UR (UL U0))
            in
            let_tensor qbool q first
              { run_split = fun b1 x1 ->
                case_bool ~result:P.q ~scrutinee:(use b1)
                  ~zero:(Op.apply Op.h (use x1)) ~one_:(use x1)
                  ~using:(UL (UR U0)) }
              (UL (UL U0)) } }
  let two_cases_control = two_cases false
  let two_cases_capture = two_cases true

  (* One binary case on (Q + Q) + Q: the left arm owns the two flat words
     of the left summand, the right arm the third. *)
  let grouped =
    let left = P.plus P.q P.q in
    let tag = S.data (P.plus left P.q) in
    let out = S.tensor tag q in
    lam ~name:"tag" tag (S.lolli q out)
      { run_lam = fun b ->
        lam ~name:"x" q out
          { run_lam = fun x ->
            case ~left ~right:P.q ~result:P.q ~scrutinee:(use b)
              ~left_branch:(Op.apply Op.h (neutral x))
              ~right_branch:(Op.apply Op.s (use x))
              ~using:(UR (UL U0)) } }

  (* DistL then TwistPlus: the leaf's certified ingress is the shared
     distributor chart, not the canonical one. *)
  let retained x =
    let operand = lam ~name:"h" fn q
      { run_lam = fun h -> app (use h) (use x) (UL (UR U0)) } in
    let_tensor q fn (Op.apply (capture Ground.q q Ground.q) operand)
      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) }
      (UL U0)
  let dist_twist mode =
    let a = P.tensor P.q P.q in
    let sum = S.data (P.plus a P.q) in
    let ac = P.tensor a P.q in
    let bc = P.tensor P.q P.q in
    let result = S.data (P.plus bc ac) in
    lam ~name:"s" sum (S.lolli q result)
      { run_lam = fun s ->
          lam ~name:"x" q result
            { run_lam = fun x ->
                let x = if mode then retained x else use x in
                let data = pair (use s) x (UR (UL U0)) in
                let dist = Op.apply (Op.dist_left a P.q P.q) data in
                Op.apply (Op.twist_plus ac bc) dist } }
  let dist_twist_ordinary = dist_twist false
  let dist_twist_capture = dist_twist true

  (* the same distributor in both arms of a coherent case: the completed
     arm chart (the shared layout) is the case's published chart *)
  let join_frame =
    let a = P.tensor P.q P.q in
    let sum = S.data (P.plus a P.q) in
    let input = S.tensor sum q in
    let out = P.plus (P.tensor a P.q) (P.tensor P.q P.q) in
    let result = S.tensor qbool (S.data out) in
    let dist v =
      let_tensor sum q (use v)
        { run_split = fun s x ->
            Op.apply (Op.dist_left a P.q P.q)
              (pair (use s) (retained x) (UL (UR U0))) }
        (UL U0) in
    lam ~name:"b" qbool (S.lolli input result)
      { run_lam = fun b ->
          lam ~name:"v" input result
            { run_lam = fun v ->
                case_bool ~result:out ~scrutinee:(use b)
                  ~zero:(dist v) ~one_:(dist v)
                  ~using:(UR (UL U0)) } }
end

(* ------------------------------------------------------------------ *)
(* Review of 3d87cc9 (architect, 2026-12-09): the typed arm partition   *)
(* on the issued legal words, the scrutinee's issued chart through the  *)
(* case, and the issued chart at a continuation cut and an abstract port *)
(* ------------------------------------------------------------------ *)

module Review_3d87cc9 = struct
  let fn = S.lolli q q

  let neutral x =
    let operand = lam ~name:"h" fn q
      { run_lam = fun h -> app (use h) (use x) (UL (UR U0)) } in
    let_tensor q fn (Op.apply (capture Ground.q q Ground.q) operand)
      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) }
      (UL U0)

  (* flat words 00, 01, 10 are legal; 01 and 10 select the same right arm *)
  let right_grouped =
    let right = P.plus P.q P.q in
    let tag = S.data (P.plus P.q right) in
    let out = S.tensor tag q in
    lam ~name:"tag" tag (S.lolli q out)
      { run_lam = fun b ->
        lam ~name:"x" q out
          { run_lam = fun x ->
            case ~left:P.q ~right ~result:P.q ~scrutinee:(use b)
              ~left_branch:(Op.apply Op.h (neutral x))
              ~right_branch:(Op.apply Op.s (use x))
              ~using:(UR (UL U0)) } }

  (* the distributor on the scrutinee: its issued chart is the through face *)
  let scrutinee_frame =
    let a = P.tensor P.q P.q in
    let input = S.tensor (S.data (P.plus a P.q)) q in
    let left = P.tensor a P.q in
    let right = P.tensor P.q P.q in
    let result = S.tensor (S.data (P.plus left right)) q in
    lam ~name:"v" input (S.lolli q result)
      { run_lam = fun v ->
          lam ~name:"y" q result
            { run_lam = fun y ->
                case ~left ~right ~result:P.q
                  ~scrutinee:(Op.apply (Op.dist_left a P.q P.q) (use v))
                  ~left_branch:(neutral y) ~right_branch:(use y) ~using:(UR (UL U0)) } }

  (* λj px inp. let (p,k) = d(λh. j (h px)) in (p, k (dist_left inp)): the
     distributor's shared chart enters the continuation and the abstract
     consumer j through the same typed face match *)
  let receipt_frame =
    let a = P.tensor P.q P.q in
    let s0 = P.plus a P.q in
    let i = S.data (P.tensor s0 P.q) in
    let o = S.data (P.plus (P.tensor a P.q) (P.tensor P.q P.q)) in
    let jty = S.lolli o q in
    let hty = S.lolli q o in
    let r = S.tensor q q in
    lam ~name:"j" jty (S.lolli q (S.lolli i r))
      { run_lam = fun j ->
        lam ~name:"px" q (S.lolli i r)
          { run_lam = fun px ->
            lam ~name:"inp" i r
              { run_lam = fun inp ->
                let body =
                  lam ~name:"h" hty q
                    { run_lam = fun h ->
                      app (use j) (app (use h) (use px) (UL (UR U0)))
                        (UR (UR (UL U0))) } in
                let_tensor q (S.lolli o q) (Op.apply (capture Ground.q o Ground.q) body)
                  { run_split = fun p k ->
                    pair (use p)
                      (app (use k) (Op.apply (Op.dist_left a P.q P.q) (use inp))
                         (UL (UR U0)))
                      (UL (UR (UR U0))) }
                  (UR (UL (UL U0))) } } }
end

(* ------------------------------------------------------------------ *)
(* Review of 6222814 (architect, 2026-12-09): the face required at a    *)
(* compound connection; the certified Source arm with a shared context  *)
(* of two binders                                                       *)
(* ------------------------------------------------------------------ *)

module Review_6222814 = struct
  let fn = S.lolli q q

  let retained x =
    let operand = lam ~name:"h" fn q
      { run_lam = fun h -> app (use h) (use x) (UL (UR U0)) } in
    let_tensor q fn (Op.apply (capture Ground.q q Ground.q) operand)
      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) }
      (UL U0)

  (* TwistPlus ⊗ Id on a distributed value beside an independent qubit:
     tensor functoriality -- the distributed component keeps its chart *)
  let composite_frame =
    let a = P.tensor P.q P.q in
    let sum = S.data (P.plus a P.q) in
    let ac = P.tensor a P.q in
    let bc = P.tensor P.q P.q in
    let result = S.tensor (S.data (P.plus bc ac)) q in
    lam ~name:"s" sum (S.lolli q (S.lolli q result))
      { run_lam = fun s ->
          lam ~name:"x" q (S.lolli q result)
            { run_lam = fun x ->
                lam ~name:"z" q result
                 { run_lam = fun z ->
                   let dist = Op.apply (Op.dist_left a P.q P.q)
                     (pair (use s) (retained x) (UR (UL U0))) in
                   Op.apply (Op.tensor (Op.twist_plus ac bc) (Op.id q))
                     (pair dist (use z) (UR (UL (UL U0)))) } } }

  (* Q + (Q + Q) with two shared bindings: Source unpacks the shared
     context inside each arm and forwards the selected payload *)
  let shared_case =
    let right = P.plus P.q P.q in
    let tag = S.data (P.plus P.q right) in
    let body = S.tensor q q in
    let out = S.tensor tag body in
    lam ~name:"tag" tag (S.lolli q (S.lolli q out))
      { run_lam = fun b ->
        lam ~name:"x" q (S.lolli q out)
          { run_lam = fun x ->
            lam ~name:"y" q out
              { run_lam = fun y ->
                case ~left:P.q ~right ~result:(P.tensor P.q P.q) ~scrutinee:(use b)
                  ~left_branch:(pair (Op.apply Op.h (retained x)) (use y) (UR (UL U0)))
                  ~right_branch:(pair (Op.apply Op.s (use x)) (use y) (UR (UL U0)))
                  ~using:(UR (UR (UL U0))) } } }
end

(* ------------------------------------------------------------------ *)
(* Review of bfe4cb9 and the architecture audit (architect, 2026-12-09): *)
(* the tensor projection follows the producer's actual wire selection;  *)
(* a cut forms a common register from the issued spans; the one-label   *)
(* datatype case                                                         *)
(* ------------------------------------------------------------------ *)

module Review_bfe4cb9 = struct
  module One = Datatype.Make (struct
    type tail = Datatype.zero
    let name = "One"
    let labels = Datatype.VCons ("One", Datatype.VNil)
  end) ()

  module D3 = Datatype.Make (struct
    type tail = Datatype.n2
    let name = "ReviewD3"
    let labels = Datatype.("A" @: "B" @: "C" @: VNil)
  end) ()

  let fn = S.lolli q q

  let neutral x =
    let operand = lam ~name:"h" fn q
      { run_lam = fun h -> app (use h) (use x) (UL (UR U0)) } in
    let_tensor q fn (Op.apply (capture Ground.q q Ground.q) operand)
      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) }
      (UL U0)

  (* undist_right at Q, One, Q + One (all ground-sum evidence): the inverse
     issues [tag, x, payload0, payload1]; the split exposes x by the
     producer's wire selection and H acts on it; the sibling passes *)
  let single = Ground_sum.of_ground One.ground
  let qubit = Ground_sum.of_ground Ground.q
  let larger = Ground_sum.plus qubit single
  let result_sum = S.data (Ground_sum.to_p (Ground_sum.plus single larger))
  let input = S.data (P.plus (P.tensor P.q One.p) (P.tensor P.q (Ground_sum.to_p larger)))
  let captured_h x =
    let operand = lam ~name:"h" fn q
      { run_lam = fun h -> app (use h) (Op.apply Op.h (use x)) (UL (UR U0)) } in
    let_tensor q fn (Op.apply (capture Ground.q q Ground.q) operand)
      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) } (UL U0)
  let joint_projection =
    lam ~name:"u" input (S.tensor q result_sum)
      { run_lam = fun u ->
        let_tensor q result_sum (Op.apply (Op.undist_right qubit single larger) (use u))
          { run_split = fun x tag -> pair (captured_h x) (use tag) (UL (UR U0)) }
          (UL U0) }

  (* dist_left at D3, One, Q: the distributor's certified ingress is a
     four-wire shared chart, the producer a three-wire face; the cut forms
     the common register with reserved padding before aligning *)
  let sum = S.data (P.plus D3.p One.p)
  let output = S.data (P.plus (P.tensor D3.p P.q) (P.tensor One.p P.q))
  let common_carrier =
    lam ~name:"in" (S.tensor sum q) output
      { run_lam = fun input ->
        let_tensor sum q (use input)
          { run_split = fun tag x ->
            Op.apply (Op.dist_left D3.p One.p P.q)
              (pair (use tag) (neutral x) (UL (UR U0))) }
          (UL U0) }

  (* the one-label datatype case: one arm, an empty guard *)
  let one_label cap =
    lam ~name:"tag" One.s (S.lolli q (S.tensor One.s q))
      { run_lam = fun tag ->
          lam ~name:"x" q (S.tensor One.s q)
            { run_lam = fun x ->
                One.cases ~result:P.q ~scrutinee:(use tag)
                  ~branches:Datatype.(Op.apply Op.x (if cap then neutral x else use x) @: VNil)
                  ~using:(UR (UL U0)) } }
  let one_label_plain = one_label false
  let one_label_capture = one_label true
end

(* ------------------------------------------------------------------ *)
(* Review of e0d2b16 (architect, 2026-12-10): the common carrier in     *)
(* either direction and a wider issued result; the scrutinee's path     *)
(* through the bridge when the arm's result is itself a sum             *)
(* ------------------------------------------------------------------ *)

module Review_e0d2b16 = struct
  module D1 = Datatype.Make (struct
    type tail = Datatype.zero
    let name = "PreserveD1"
    let labels = Datatype.("A" @: VNil)
  end) ()
  module D3 = Datatype.Make (struct
    type tail = Datatype.n2
    let name = "PreserveD3"
    let labels = Datatype.("A" @: "B" @: "C" @: VNil)
  end) ()
  module D5 = Datatype.Make (struct
    type tail = Datatype.n4
    let name = "PreserveD5"
    let labels = Datatype.("A" @: "B" @: "C" @: "D" @: "E" @: VNil)
  end) ()

  let fn = S.lolli q q
  let neutral x =
    let operand = lam ~name:"h" fn q
      { run_lam = fun h -> app (use h) (use x) (UL (UR U0)) } in
    let_tensor q fn (Op.apply (capture Ground.q q Ground.q) operand)
      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) }
      (UL U0)

  (* a five-wire producer into the distributor's four-wire certified
     ingress: the cut forms the common register in this direction too *)
  let wide_producer =
    let qq = P.tensor P.q P.q in
    let sum = S.data (P.plus D3.p qq) in
    let output = S.data (P.plus (P.tensor D3.p P.q) (P.tensor qq P.q)) in
    lam ~name:"in" (S.tensor sum q) output
      { run_lam = fun input ->
        let_tensor sum q (use input)
          { run_split = fun tag x ->
            Op.apply (Op.dist_left D3.p qq P.q)
              (pair (use tag) (neutral x) (UL (UR U0))) }
          (UL U0) }

  (* undist_right at Q, D5, D1: the inverse's issued egress spans five
     wires for a four-wide result; the split follows the producer's wire
     selection and the export carries the sibling onto the ABI face *)
  let wide_egress =
    let input = S.data (P.plus (P.tensor P.q D5.p) (P.tensor P.q D1.p)) in
    let tag = S.data (P.plus D5.p D1.p) in
    let gs = Ground_sum.of_ground in
    lam ~name:"in" input (S.tensor q tag)
      { run_lam = fun input ->
        let_tensor q tag
          (Op.apply (Op.undist_right (gs Ground.q) (gs D5.ground) (gs D1.ground)) (use input))
          { run_split = fun x selector -> pair (neutral x) (use selector) (UL (UR U0)) }
          (UL U0) }

  (* the one-label case whose sole arm returns the shared Q + Q value: the
     scrutinee-through is the left output component, not the arm's sum *)
  let sum_result_case capturing =
    let sum_p = P.plus P.q P.q in
    let sum = S.data sum_p in
    let result = S.tensor (S.tensor D1.s sum) q in
    lam ~name:"tag" D1.s (S.lolli sum (S.lolli q result))
      { run_lam = fun tag ->
        lam ~name:"s" sum (S.lolli q result)
          { run_lam = fun s ->
            lam ~name:"x" q result
              { run_lam = fun x ->
                let case = D1.cases ~result:sum_p ~scrutinee:(use tag)
                  ~branches:Datatype.(use s @: VNil) ~using:(UR (UL U0)) in
                pair case (if capturing then neutral x else use x)
                  (UR (UL (UL U0))) } } }
  let sum_result_case_capture = sum_result_case true
  let sum_result_case_control = sum_result_case false
end

(* ------------------------------------------------------------------ *)
(* Review of 997349d (architect, 2026-12-10): the same matched cut      *)
(* through a deferred answer, a wider scrutinee's through path, both    *)
(* arms of a join, and the published receipt                            *)
(* ------------------------------------------------------------------ *)

module Review_997349d = struct
  module D1 = Datatype.Make (struct
    type tail = Datatype.zero
    let name = "ConnectedD1"
    let labels = Datatype.("One" @: VNil)
  end) ()
  module D5 = Datatype.Make (struct
    type tail = Datatype.n4
    let name = "ConnectedD5"
    let labels = Datatype.("A" @: "B" @: "C" @: "D" @: "E" @: VNil)
  end) ()

  let input_ty = S.data (P.plus (P.tensor P.q D5.p) (P.tensor P.q D1.p))
  let selector_ty = S.data (P.plus D5.p D1.p)
  let gs = Ground_sum.of_ground
  let inverse = Op.undist_right (gs Ground.q) (gs D5.ground) (gs D1.ground)

  let neutral ground ty x =
    let fn = S.lolli ty ty in
    let operand = lam ~name:"h" fn ty
      { run_lam = fun h -> app (use h) (use x) (UL (UR U0)) } in
    let_tensor ty fn (Op.apply (capture ground ty ground) operand)
      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) }
      (UL U0)

  (* the wider issued selector feeds Source.case and comes back unchanged;
     the D1 arm applies H to x *)
  let guarded_through =
    lam ~name:"in" input_ty (S.tensor selector_ty q)
      { run_lam = fun input ->
        let_tensor q selector_ty (Op.apply inverse (use input))
          { run_split = fun x selector ->
            case ~left:D5.p ~right:D1.p ~result:P.q ~scrutinee:(use selector)
              ~left_branch:(neutral Ground.q q x)
              ~right_branch:(Op.apply Op.h (neutral Ground.q q x))
              ~using:(UR (UL U0)) }
          (UL U0) }

  (* the wider selector supplied to a captured continuation whose open
     answer was handed to the fixed port j.dom (`open_answer true` is the
     direct control supplying j itself) *)
  let open_answer direct =
    let jty = S.lolli selector_ty q in
    let hty = S.lolli q selector_ty in
    let result = S.tensor q (S.tensor q q) in
    lam ~name:"j" jty (S.lolli q (S.lolli input_ty result))
      { run_lam = fun j ->
        lam ~name:"px" q (S.lolli input_ty result)
          { run_lam = fun px ->
            lam ~name:"inp" input_ty result
              { run_lam = fun inp ->
                let_tensor q selector_ty (Op.apply inverse (use inp))
                  { run_split = fun x selector ->
                    if direct then
                      pair (neutral Ground.q q x)
                        (pair (use px) (app (use j) (use selector) (UR (UL U0)))
                           (UR (UL (UR U0))))
                        (UL (UR (UR (UR U0))))
                    else
                      let operand = lam ~name:"h" hty q
                        { run_lam = fun h ->
                          app (use j) (app (use h) (use px) (UL (UR U0)))
                            (UR (UR (UL U0))) } in
                      let_tensor q jty
                        (Op.apply (capture Ground.q selector_ty Ground.q) operand)
                        { run_split = fun p k ->
                          pair (use x)
                            (pair (use p) (app (use k) (use selector) (UL (UR U0)))
                               (UL (UR (UR U0))))
                            (UR (UR (UL (UR U0)))) }
                        (UR (UR (UL (UL U0)))) }
                  (UL (UR (UR U0))) } } }
  let open_answer_capture = open_answer false
  let open_answer_direct = open_answer true

  (* two identity arms with the same result type and issued spans of four
     and five wires *)
  let join_arms =
    let value_p = P.tensor P.q (P.plus D5.p D1.p) in
    let value = S.data value_p in
    let result = S.tensor qbool value in
    let distribute = Op.dist_right P.q D5.p D1.p in
    lam ~name:"b" qbool (S.lolli value result)
      { run_lam = fun b ->
        lam ~name:"v" value result
          { run_lam = fun v ->
            case_bool ~result:value_p ~scrutinee:(neutral Ground.qbool qbool b)
              ~zero:(use v)
              ~one_:(Op.apply inverse (Op.apply distribute (use v)))
              ~using:(UR (UL U0)) } }
end

(* ------------------------------------------------------------------ *)
(* Review of 49eff07 (architect, 2026-12-10): a case plans its guards    *)
(* on a selector the continuation supplies later, in another chart of   *)
(* the same span                                                        *)
(* ------------------------------------------------------------------ *)

module Review_49eff07 = struct
  module One = Datatype.Make (struct
    type tail = Datatype.zero
    let name = "DelayedOne"
    let labels = Datatype.("One" @: VNil)
  end) ()

  let right = P.plus P.q One.p
  let selector = S.data (P.plus One.p right)
  let input = S.data (P.plus (P.tensor P.q One.p) (P.tensor P.q right))
  let result = S.tensor q (S.tensor q (S.tensor q q))
  let gs = Ground_sum.of_ground
  let inverse =
    Op.undist_right (gs Ground.q) (gs One.ground) (Ground_sum.plus (gs Ground.q) (gs One.ground))
  let hty = S.lolli q selector
  let jty = S.lolli selector q
  let rty = S.tensor q q
  let kty = S.lolli selector rty

  (* case (h px) inside the captured operand: the guards are planned on the
     open answer (canonical chart (0,2,3,4) on three wires); the
     continuation later supplies undist_right's issued selector, three
     wires with codes (0,4,5,6) -- the same span, another chart *)
  let delayed_selector =
    lam ~name:"j" jty (S.lolli q (S.lolli q (S.lolli input result)))
      { run_lam = fun j ->
        lam ~name:"x" q (S.lolli q (S.lolli input result))
          { run_lam = fun x ->
            lam ~name:"px" q (S.lolli input result)
              { run_lam = fun px ->
                lam ~name:"inp" input result
                  { run_lam = fun inp ->
                    let_tensor q selector (Op.apply inverse (use inp))
                      { run_split = fun y supplied ->
                        let operand = lam ~name:"h" hty rty
                          { run_lam = fun h ->
                            let arms =
                              case ~left:One.p ~right ~result:P.q
                                ~scrutinee:(app (use h) (use px) (UL (UR U0)))
                                ~left_branch:(use x) ~right_branch:(Op.apply Op.h (use x))
                                ~using:(UL (UL (UR U0)))
                            in
                            let_tensor selector q arms
                              { run_split = fun t z ->
                                pair (use z) (app (use j) (use t) (UR (UL U0)))
                                  (UR (UL (UR U0))) }
                              (UL (UL (UL (UR U0)))) }
                        in
                        let_tensor q kty
                          (Op.apply (capture Ground.q selector (Ground.tensor Ground.q Ground.q)) operand)
                          { run_split = fun p k ->
                            pair (use y)
                              (pair (use p)
                                 (app (use k) (use supplied) (UL (UR U0))) (UL (UR (UR U0))))
                              (UR (UR (UL (UR U0)))) }
                          (UR (UR (UL (UL (UL U0))))) }
                      (UL (UR (UR (UR U0)))) } } } }
end
(* The same cut authority resolves open arm layouts, settles local families,
   and records a guarded transport across more than one ingress factor. *)
module Review_6e10a24 = struct
  let branch_local_family =
    let result = S.tensor qbool qq in
    let provider = lam qq qq { run_lam = fun u -> use u } in
    let handle = Family.run (Family.port (Ground.tensor Ground.q Ground.q) q q)
        ~result:Ground.q in
    lam qbool (S.lolli qq result)
      { run_lam = fun tag ->
        lam qq result
          { run_lam = fun v ->
            let client = lam (S.lolli qq q) q
              { run_lam = fun f -> app (use f) (use v) (UL (UR U0)) } in
            case_bool ~result:(P.tensor P.q P.q) ~scrutinee:(use tag)
              ~zero:(use v) ~one_:(Op.apply handle (pair provider client (UR U0)))
              ~using:(UR (UL U0)) } }

  let open_join (type a b) (a : a Ground_sum.t) (b : b Ground_sum.t) =
    let ap = Ground_sum.to_p a and bp = Ground_sum.to_p b in
    let vp = P.tensor P.q (P.plus ap bp) in
    let vty = S.data vp in
    let aty = S.tensor vty q in
    let jty = S.lolli vty q and hty = S.lolli q aty in
    let rty = S.tensor qbool qq in
    let output = S.tensor q rty and kty = S.lolli aty rty in
    let ground_r = Ground.tensor Ground.qbool (Ground.tensor Ground.q Ground.q) in
    let dist = Op.dist_right P.q ap bp in
    let undist = Op.undist_right (Ground_sum.of_ground Ground.q) a b in
    lam jty (S.lolli qbool (S.lolli q (S.lolli aty output)))
      { run_lam = fun j ->
        lam qbool (S.lolli q (S.lolli aty output))
          { run_lam = fun tag ->
            lam q (S.lolli aty output)
              { run_lam = fun px ->
                lam aty output
                  { run_lam = fun arg ->
                    let operand = lam hty rty
                      { run_lam = fun h ->
                        let_tensor vty q (app (use h) (use px) (UL (UR U0)))
                          { run_split = fun v e ->
                            let c = case_bool ~result:vp ~scrutinee:(use tag)
                              ~zero:(use v) ~one_:(Op.apply undist (Op.apply dist (use v)))
                              ~using:(UR (UL U0)) in
                            let_tensor qbool vty c
                              { run_split = fun b v' ->
                                pair (use b)
                                  (pair (app (use j) (use v') (UR (UL U0))) (use e)
                                     (UL (UR (UL U0))))
                                  (UL (UR (UR (UR U0)))) }
                              (UL (UR (UL (UR U0)))) }
                          (UL (UL (UR (UR U0)))) } in
                    let_tensor q kty (Op.apply (capture Ground.q aty ground_r) operand)
                      { run_split = fun p k ->
                        pair (use p) (app (use k) (use arg) (UL (UR U0)))
                          (UL (UR (UR U0))) }
                      (UR (UL (UL (UL U0)))) } } } }

  let open_join_wide =
    open_join (Ground_sum.of_ground D5.ground) (Ground_sum.of_ground D1.ground)

  let open_join_equal =
    let one = Ground_sum.of_ground D1.ground in
    open_join one (Ground_sum.plus (Ground_sum.of_ground Ground.q) one)

  let guarded_receipt =
    let vp = P.tensor P.q (P.plus D5.p D1.p) in
    let vty = S.data vp in
    let ground_r = Ground.tensor Ground.qbool (Ground.tensor Ground.q Ground.q) in
    let result = Ground.to_s ground_r in
    let jty = S.lolli vty q and kty = S.lolli q result in
    let gs = Ground_sum.of_ground in
    let dist = Op.dist_right P.q D5.p D1.p in
    let undist = Op.undist_right (gs Ground.q) (gs D5.ground) (gs D1.ground) in
    lam ~name:"aa_j" jty (S.lolli qbool (S.lolli vty (S.lolli q result)))
      { run_lam = fun j ->
        lam ~name:"bb_b" qbool (S.lolli vty (S.lolli q result))
          { run_lam = fun b ->
            lam ~name:"cc_v" vty (S.lolli q result)
              { run_lam = fun v ->
                lam ~name:"dd_px" q result
                  { run_lam = fun px ->
                    let operand = lam qq_l result
                      { run_lam = fun h ->
                        let branches = case_bool ~result:vp ~scrutinee:(use b)
                          ~zero:(use v) ~one_:(Op.apply undist (Op.apply dist (use v)))
                          ~using:(UR (UL U0)) in
                        let_tensor qbool vty branches
                          { run_split = fun t w ->
                            let from_j = app (use j) (use w) (UR (UL U0)) in
                            let from_h = app (use h) (use px) (UL (UR U0)) in
                            pair (use t) (pair from_j from_h (UL (UR (UR (UL U0)))))
                              (UL (UR (UR (UR (UR U0))))) }
                          (UR (UR (UL (UL (UR U0))))) } in
                    let_tensor q kty (Op.apply (capture Ground.q q ground_r) operand)
                      { run_split = fun p k -> app (use k) (use p) (UR (UL U0)) }
                      (UL (UL (UL (UL U0)))) } } } }
end

module Casepar = struct
  let bool_h =
    let result = S.lolli (S.lolli qbool S.one) qq_l in
    lam ~name:"b" qbool result
      { run_lam = fun b ->
        casepar_bool0 ~result:qq_l ~scrutinee:(use b)
          ~zero:(Op.value (Op.id q)) ~one_:(Op.value Op.h) }

  let shared =
    let result = S.lolli q qq in
    let case_result = S.lolli (S.lolli qbool S.one) result in
    let arm c gate =
      lam ~name:"x" q qq
        { run_lam = fun x ->
          Op.apply gate (Op.apply Op.cx (pair (use c) (use x) (UR (UL U0)))) }
    in
    lam ~name:"b" qbool (S.lolli q case_result)
      { run_lam = fun b ->
        lam ~name:"c" q case_result
          { run_lam = fun c ->
            casepar_bool ~result ~scrutinee:(use b)
              ~zero:(arm c (Op.id qq))
              ~one_:(arm c (Op.tensor (Op.id q) Op.s))
              ~using:(UR (UL U0)) } }

  let padded =
    let b_ty = S.data (P.plus P.q D3.p) in
    let result = S.lolli (S.lolli b_ty S.one) qq_l in
    lam ~name:"b" b_ty result
      { run_lam = fun b ->
        casepar0 ~left:P.q ~right:D3.p ~result:qq_l ~scrutinee:(use b)
          ~left_branch:(Op.value (Op.id q)) ~right_branch:(Op.value Op.s) }

  let sink_flip =
    let sink_ty = S.lolli qbool S.one in
    lam ~name:"b" qbool (S.lolli sink_ty qq_l)
      { run_lam = fun b ->
        lam ~name:"k" sink_ty qq_l
          { run_lam = fun k ->
            lam ~name:"x" q q
              { run_lam = fun x ->
                let choice = casepar_bool0 ~result:qq_l ~scrutinee:(use b)
                  ~zero:(Op.value (Op.id q)) ~one_:(Op.value Op.s) in
                let sink =
                  lam ~name:"s" qbool S.one
                    { run_lam = fun s ->
                      app (use k) (Op.apply Op.not_bool (use s)) (UR (UL U0)) } in
                app (app choice sink (UR (UL U0))) (use x) (UR (UL (UL U0))) } } }

  let wider_selector =
    let open Review_997349d in
    let result = S.lolli (S.lolli selector_ty S.one) q in
    lam ~name:"input" input_ty result
      { run_lam = fun input ->
        let_tensor q selector_ty (Op.apply inverse (use input))
          { run_split = fun x selector ->
            casepar ~left:D5.p ~right:D1.p ~result:q ~scrutinee:(use selector)
              ~left_branch:(use x) ~right_branch:(Op.apply Op.h (use x))
              ~using:(UR (UL U0)) }
          (UL U0) }

  (* Branches take a function and return another. These fixtures export
     the result itself, without an eager caller that could hide a bad slot. *)
  let deep =
    let result = S.lolli qq_l qq_l in
    let case_result = S.lolli (S.lolli qbool S.one) result in
    let arm gate =
      lam ~name:"f" qq_l qq_l
        { run_lam = fun f ->
          lam ~name:"x" q q
            { run_lam = fun x ->
              Op.apply gate (app (use f) (Op.apply Op.h (use x)) (UR (UL U0))) } }
    in
    lam ~name:"b" qbool case_result
      { run_lam = fun b ->
        casepar_bool0 ~result ~scrutinee:(use b)
          ~zero:(arm (Op.id q)) ~one_:(arm Op.s) }

  let nested_sink =
    let sink_ty = S.lolli q S.one in
    let result = S.lolli sink_ty sink_ty in
    let case_result = S.lolli (S.lolli qbool S.one) result in
    let zero = lam ~name:"f" sink_ty sink_ty { run_lam = fun f -> use f } in
    let one_ =
      lam ~name:"g" sink_ty sink_ty
        { run_lam = fun g ->
          lam ~name:"x" q S.one
            { run_lam = fun x ->
              app (use g) (Op.apply Op.s (use x)) (UR (UL U0)) } }
    in
    lam ~name:"b" qbool case_result
      { run_lam = fun b -> casepar_bool0 ~result ~scrutinee:(use b) ~zero ~one_ }

  let unit_result =
    let result = S.lolli S.one S.one in
    let case_result = S.lolli (S.lolli qbool S.one) result in
    let id = lam ~name:"u" S.one S.one { run_lam = fun u -> use u } in
    lam ~name:"b" qbool case_result
      { run_lam = fun b ->
        casepar_bool0 ~result ~scrutinee:(use b) ~zero:id ~one_:id }
end


type switch_bit = Zero | One [@@source.datatype]

let%source datatype_switch_abstract
    (f : (q, q) lolli) (g : (q, q) lolli)
    (input : (Switch_bit.t, q) tensor) =
  let (tag, x) = split input in
  match tag with
  | Zero -> f (g x)
  | One -> g (f x)

let%source datatype_switch_padded
    (f : (q, q) lolli) (g : (q, q) lolli)
    (input : (D3.t, q) tensor) =
  let (tag, x) = split input in
  match tag with
  | A -> f (g x)
  | B -> g (f x)
  | C -> f (g x)

module Datatype_switch = struct
  let abstract = datatype_switch_abstract
  let padded = datatype_switch_padded

  (* Apply the same Source switch at each degree of specialization. *)
  let partial = app abstract (Op.value Op.h) U0
  let closed = app partial (Op.value Op.s) U0

  let interference =
    let flip = Switch_bit.involution_permute Datatype.(1 @: 0 @: VNil) in
    let mix theta = Op.tensor (Op.exp_i theta flip) (Op.id q) in
    let tagged = S.tensor Switch_bit.s q in
    let theta = Float.pi /. 4.0 in
    lam ~name:"input" tagged tagged
      { run_lam = fun input ->
          Op.apply (mix (-. theta))
            (app closed (Op.apply (mix theta) (use input)) (UR U0)) }
end
