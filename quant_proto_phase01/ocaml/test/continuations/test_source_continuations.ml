(* The continuation frontend through the real bridge, from OCaml: pins for
   the emitted programs (wire counts, gate counts, the recorded routing),
   circuit equality between [let%handle] programs and handwritten sealed
   oracles, and the named refusal travelling through the compile error.

   Phase-sensitive matrix oracles live in
   python/tests/test_source_continuations_bridge.py over the same programs
   (dump_continuation_fixtures). *)

open Qpl_surface
open Source
open Continuation_programs

let failures = ref 0

let check name condition detail =
  if condition then Printf.printf "  PASS  %s\n%!" name
  else begin
    incr failures;
    Printf.printf "  FAIL  %s (%s)\n%!" name detail
  end

let ints l = String.concat "," (List.map string_of_int l)

let show name term =
  match Bridge.compile_show (emit term) with
  | Bridge.CompileOk (perm, gates) ->
      Printf.printf "%s: wires=%d gates=%d perm=[%s]\n%!" name perm.Bridge.n
        gates (ints perm.Bridge.new_to_old);
      Some (perm.Bridge.n, perm.Bridge.new_to_old, gates)
  | Bridge.CompileError e ->
      incr failures;
      Printf.printf "  FAIL  %s did not compile: %s\n%!" name e;
      None

(* the recorded routing before materialization is part of the contract:
   a lambda carrier exposes [dom | cod], the pairing reads the result *)
let pin name term ~wires ~gates ~perm =
  match show name term with
  | None -> ()
  | Some (n, p, g) ->
      check (name ^ ": wires") (n = wires) (Printf.sprintf "%d" n);
      check (name ^ ": gates") (g = gates) (Printf.sprintf "%d" g);
      check (name ^ ": routing") (p = perm) (ints p)

let equal name a b =
  match Bridge.eq_circ (emit a) (emit b) with
  | Bridge.EqCircOk (eq, fidelity) ->
      check name (eq && fidelity > 0.999999)
        (Printf.sprintf "equal=%b fidelity=%f" eq fidelity)
  | Bridge.EqCircError e -> check name false e

(* ------------------------------------------------------------------ *)
(* sealed oracles                                                      *)
(* ------------------------------------------------------------------ *)

(* λf. λx. f x : the identity on a provider, what `shadow` must be *)
let eta_provider =
  lam ~name:"f" data_u_ty (S.lolli q qq)
    { run_lam =
        fun f ->
          lam ~name:"x" q qq
            { run_lam = fun x -> app (use f) (use x) (UR (UL U0)) } }

(* the binary family written in the sealed API: what the surface program
   e2_forward elaborates to, by hand *)
let e2_oracle =
  let res = S.tensor q qq in
  lam ~name:"u" data_u_ty (S.lolli data_u_ty (S.lolli q res))
    { run_lam =
        fun u ->
          lam ~name:"v" data_u_ty (S.lolli q res)
            { run_lam =
                fun v ->
                  lam ~name:"x" q res
                    { run_lam =
                        fun x ->
                          let client =
                            lam ~name:"fs" (S.tensor qq_l qq_l) q
                              { run_lam =
                                  fun fs ->
                                    let_tensor ~left_name:"f" ~right_name:"g"
                                      qq_l qq_l (use fs)
                                      { run_split =
                                          fun f g ->
                                            app (use g)
                                              (app (use f) (use x) (UL (UR U0)))
                                              (UR (UL (UR U0))) }
                                      (UL (UR U0)) }
                          in
                          Op.apply (Family.run f2_shape ~result:Ground.q)
                            (pair (pair (use u) (use v) (UR (UL U0))) client
                               (UR (UL (UL U0)))) } } }

let () =
  Printf.printf "== continuation frontend through the bridge\n%!";
  (* capture *)
  pin "closed H-Z-H" closed_hzh ~wires:2 ~gates:3 ~perm:[1; 0];
  pin "neutral readout" neutral_h ~wires:4 ~gates:1 ~perm:[1; 0; 3; 2];
  pin "direct application" direct_h ~wires:4 ~gates:1 ~perm:[1; 0; 3; 2];
  equal "neutral readout == direct application" neutral_h direct_h;
  (* [a asks; a takes; a returns | k asks; k returns; p].
     The caller of k supplies its question at 3, which feeds 1. *)
  pin "compose d twist" compose_capture_twist ~wires:6 ~gates:0
    ~perm:[5; 3; 4; 1; 2; 0];
  equal "Op.compose lowering == direct" compose_capture_twist
    direct_capture_twist;
  (* inverse laws: pure wiring on the carrier of (P ⊸ Q) ⊸ R and P ⊗ (Q ⊸ R) *)
  pin "resume . capture (q, q⊗q, D1)" (resume_of_capture Ground.q qq D1.ground)
    ~wires:6 ~gates:0 ~perm:[3; 4; 5; 0; 1; 2];
  pin "resume . capture (D3, q, D3)" (resume_of_capture D3.ground q D3.ground)
    ~wires:10 ~gates:0 ~perm:[5; 6; 7; 8; 9; 0; 1; 2; 3; 4];
  pin "resume . capture (D3⊗D3, q, D5)"
    (resume_of_capture (Ground.tensor D3.ground D3.ground) q D5.ground)
    ~wires:16 ~gates:0
    ~perm:[8; 9; 10; 11; 12; 13; 14; 15; 0; 1; 2; 3; 4; 5; 6; 7];
  (match show "capture . resume (D1, q, q)" (capture_of_resume D1.ground q Ground.q) with
   | Some (n, _, g) -> check "capture . resume: 4 wires, no gate" (n = 4 && g = 0) ""
   | None -> ());
  (* the family *)
  pin "e1 higher-order K" higher_k_data ~wires:6 ~gates:5 ~perm:[3; 4; 5; 0; 2; 1];
  pin "e2 forward" (e2_data e2_forward) ~wires:6 ~gates:6 ~perm:[3; 4; 5; 0; 1; 2];
  pin "e2 reverse" (e2_data e2_reverse) ~wires:6 ~gates:6 ~perm:[3; 4; 5; 0; 1; 2];
  equal "let%handle e2 == sealed Family.run" e2_forward e2_oracle;
  pin "e3 nested split, reordered" three_data ~wires:8 ~gates:3
    ~perm:[4; 5; 6; 7; 0; 3; 2; 1];
  pin "right-nested descriptor" right_nested_three ~wires:8 ~gates:3
    ~perm:[4; 5; 6; 7; 0; 1; 2; 3];
  pin "(g x) f" indirect_data ~wires:6 ~gates:5 ~perm:[3; 4; 5; 0; 1; 2];
  pin "shadowing group" shadow ~wires:6 ~gates:0 ~perm:[3; 4; 5; 0; 1; 2];
  equal "shadowing group == λf. λx. f x" shadow eta_provider;
  (match show "nonliteral bundle" nonliteral_bundle with
   | Some (n, _, g) -> check "nonliteral bundle: 14 wires, pure wiring" (n = 14 && g = 0) ""
   | None -> ());
  (match show "polymorphic client at arrows" instrument_arrows with
   | Some (n, _, g) -> check "polymorphic client: 12 wires, pure wiring" (n = 12 && g = 0) ""
   | None -> ());
  (* coherent cases *)
  pin "coherent K" (coherent_data coherent) ~wires:8 ~gates:5
    ~perm:[4; 5; 6; 7; 0; 1; 3; 2];
  pin "coherent relative phase" (coherent_data coherent_phase) ~wires:8 ~gates:8
    ~perm:[4; 5; 6; 7; 0; 1; 3; 2];
  pin "coherent prepared argument" (coherent_data coherent_prepared) ~wires:8
    ~gates:6 ~perm:[4; 5; 6; 7; 0; 1; 3; 2];
  pin "coherent H in one arm" (coherent_data coherent_h_one_arm) ~wires:8
    ~gates:8 ~perm:[4; 5; 6; 7; 0; 1; 3; 2];
  (* two interfaces under one case: with abstract providers the reference
     lowering is pure wiring (both arms deliver into the same ports) *)
  pin "two interfaces under one case (abstract)" coherent_two_interfaces
    ~wires:12 ~gates:0 ~perm:[4; 8; 9; 7; 0; 10; 11; 3; 6; 1; 2; 5];
  pin "two interfaces, same order, data"
    (two_interface_data coherent_two_interfaces Op.h Op.z) ~wires:8 ~gates:2
    ~perm:[4; 5; 6; 7; 0; 1; 2; 3];
  pin "two interfaces, opposite orders, data"
    (two_interface_data coherent_opposite Op.h Op.z) ~wires:8 ~gates:5
    ~perm:[4; 5; 6; 7; 0; 1; 2; 3];
  (* the common boundary contract: typed spent ports, extras through the
     block, the nested capture on the enclosing handler's ports *)
  pin "D3 family, abstract u and g, H on the answer" d3_family ~wires:10
    ~gates:1 ~perm:[4; 5; 6; 8; 0; 1; 2; 9; 7; 3];
  pin "two extras consumed after the case" two_extras_data ~wires:8 ~gates:7
    ~perm:[4; 5; 6; 7; 0; 1; 2; 3];
  (* The case returns its three data lines at 3..5. Its extra S
     consumes the question at 6 and delivers the answer at 7. *)
  pin "escaping extra, data" escaping_data ~wires:8 ~gates:6
    ~perm:[3; 4; 5; 0; 1; 2; 7; 6];
  pin "capture inside the handler" capture_in_handler ~wires:6 ~gates:0
    ~perm:[3; 4; 5; 0; 1; 2];
  equal "capture inside the handler == direct call" capture_in_handler
    direct_in_handler;
  equal "escaping extra == eager lambda beside the case" escaping_data
    escaping_reference_data;
  pin "extra handed to an abstract head" escaping_to_head_data ~wires:10
    ~gates:6 ~perm:[1; 0; 6; 7; 8; 9; 3; 4; 5; 2];
  equal "extra handed to an abstract head == r (λt. S t)" escaping_to_head_data
    escaping_to_head_reference;
  (* composition review: the callable extra through a second case and on
     the case's own answer; a capture over two dependent providers *)
  equal "extra through a second case == (case over H, case over S)"
    extra_through_second_case_data extra_through_second_case_reference;
  equal "extra on the case's own answer == case over S H"
    extra_on_the_answer_data extra_on_the_answer_reference;
  equal "capture over two providers == direct g (f x)" capture_two_providers
    direct_two_providers;
  pin "extra through a second case, data" extra_through_second_case_data
    ~wires:10 ~gates:6 ~perm:[5; 6; 7; 8; 9; 0; 1; 2; 3; 4];
  pin "extra on the case's own answer, data" extra_on_the_answer_data ~wires:6
    ~gates:6 ~perm:[3; 4; 5; 0; 1; 2];
  pin "capture over two providers" capture_two_providers ~wires:6 ~gates:2
    ~perm:[3; 4; 5; 0; 1; 2];
  (* cut closure: the returned tag consumed by the extra; two extras into
     one later computation *)
  equal "extra flips the returned tag == select, then not_bool"
    use_extra_on_tag_data tag_flip_reference_data;
  equal "two extras into one cut == (case over H Z, S X w)"
    two_extras_one_cut_data two_extras_one_cut_reference_data;
  pin "extra flips the returned tag, data" use_extra_on_tag_data ~wires:6
    ~gates:6 ~perm:[3; 4; 5; 0; 1; 2];
  pin "two extras into one cut, data" two_extras_one_cut_data ~wires:6
    ~gates:7 ~perm:[3; 4; 5; 0; 1; 2];
  (* one scoped import of enclosing interfaces across a coherent case: the
     exact matrices are judged by the Python bridge test (section 9) *)
  pin "capture inside a handler, applied on different arm inputs"
    Coherent_cases.capture_term ~wires:8 ~gates:2 ~perm:[4; 5; 6; 7; 0; 1; 2; 3];
  pin "nested family returns a lambda owing the enclosing call"
    Coherent_cases.nested_term ~wires:10 ~gates:6
    ~perm:[5; 6; 7; 8; 9; 1; 2; 3; 4; 0];
  (* review of the reference lowering: two decisions on one line, the arm
     partition of a grouped case, issued frames through composition and
     the join (exact oracles in the Python bridge test, section 10) *)
  pin "two cases on one line, control" Review_1036045.two_cases_control
    ~wires:4 ~gates:5 ~perm:[3; 2; 0; 1];
  pin "two cases on one line, capture" Review_1036045.two_cases_capture
    ~wires:4 ~gates:5 ~perm:[2; 3; 0; 1];
  pin "grouped case (Q+Q)+Q" Review_1036045.grouped
    ~wires:8 ~gates:6 ~perm:[4; 5; 6; 7; 0; 1; 2; 3];
  pin "dist_left then twist_plus, ordinary" Review_1036045.dist_twist_ordinary
    ~wires:8 ~gates:3 ~perm:[5; 6; 7; 4; 0; 1; 2; 3];
  pin "dist_left then twist_plus, capture" Review_1036045.dist_twist_capture
    ~wires:8 ~gates:2 ~perm:[4; 5; 6; 7; 0; 1; 2; 3];
  pin "the same distributor in both arms" Review_1036045.join_frame
    ~wires:10 ~gates:0 ~perm:[5; 6; 7; 8; 9; 0; 1; 2; 3; 4];
  (* review of 3d87cc9: legal words select the typed arm (exact-word
     controls), the scrutinee's issued chart through the case, the issued
     chart at a continuation cut and an abstract port *)
  pin "right-grouped case Q+(Q+Q)" Review_3d87cc9.right_grouped
    ~wires:8 ~gates:11 ~perm:[4; 5; 6; 7; 0; 1; 2; 3];
  pin "distributor on the scrutinee" Review_3d87cc9.scrutinee_frame
    ~wires:10 ~gates:0 ~perm:[5; 6; 7; 8; 9; 0; 1; 2; 3; 4];
  pin "distributed argument to a continuation and an abstract port"
    Review_3d87cc9.receipt_frame ~wires:12 ~gates:1
    ~perm:[6; 7; 8; 9; 10; 11; 0; 1; 2; 3; 5; 4];
  (* review of 6222814: the face at a compound connection (tensor
     functoriality of the leaf's ingress), the certified arm with a shared
     context of two binders *)
  pin "twist_plus (x) id on a distributed value" Review_6222814.composite_frame
    ~wires:10 ~gates:2 ~perm:[5; 6; 7; 8; 9; 0; 1; 2; 3; 4];
  pin "right-grouped case with two shared bindings" Review_6222814.shared_case
    ~wires:10 ~gates:11 ~perm:[5; 6; 7; 8; 9; 0; 1; 2; 3; 4];
  (* review of bfe4cb9 / architecture audit: the projection follows the
     producer's wire selection (H on the exposed qubit, wiring otherwise), the
     common register of a cut (one basis permutation, no other gate), the
     one-label datatype case *)
  pin "undist_right then H on the exposed qubit" Review_bfe4cb9.joint_projection
    ~wires:8 ~gates:1 ~perm:[4; 5; 6; 7; 1; 0; 2; 3];
  pin "dist_left D3 One Q over a three-wire producer" Review_bfe4cb9.common_carrier
    ~wires:7 ~gates:1 ~perm:[4; 5; 6; 0; 1; 2; 3];
  pin "one-label datatype case, capture" Review_bfe4cb9.one_label_capture
    ~wires:2 ~gates:1 ~perm:[1; 0];
  pin "one-label datatype case, plain" Review_bfe4cb9.one_label_plain
    ~wires:2 ~gates:1 ~perm:[1; 0];
  equal "one-label case: plain == capture" Review_bfe4cb9.one_label_plain
    Review_bfe4cb9.one_label_capture;
  (* review of e0d2b16 (2026-12-10): the common carrier in either
     direction (a five-wire producer into the distributor's four-wire
     ingress; a five-wire issued egress for a four-wide result carried onto
     the export face: one transport each), and the scrutinee's path through
     the bridge when the sole arm returns a sum (wiring only, equal to the
     capture-free control on every legal column) *)
  pin "wider producer into dist_left's ingress" Review_e0d2b16.wide_producer
    ~wires:9 ~gates:1 ~perm:[4; 5; 6; 7; 8; 0; 1; 2; 3];
  pin "wider issued egress of undist_right at the export face" Review_e0d2b16.wide_egress
    ~wires:9 ~gates:1 ~perm:[4; 5; 6; 7; 8; 1; 0; 2; 3];
  pin "one-label case whose arm returns a sum, capture" Review_e0d2b16.sum_result_case_capture
    ~wires:6 ~gates:0 ~perm:[3; 4; 5; 0; 1; 2];
  pin "one-label case whose arm returns a sum, control" Review_e0d2b16.sum_result_case_control
    ~wires:6 ~gates:0 ~perm:[4; 5; 3; 0; 1; 2];
  (* review of 997349d (2026-12-10): the matched cut binds a deferred answer
     (equal to the direct control), carries a wider scrutinee through its
     case, and completes both arms of a join on one carrier *)
  pin "open answer bound through the matched cut" Review_997349d.open_answer_capture
    ~wires:13 ~gates:1 ~perm:[5; 7; 8; 9; 10; 0; 11; 1; 2; 12; 6; 4; 3];
  pin "direct answer control" Review_997349d.open_answer_direct
    ~wires:13 ~gates:1 ~perm:[5; 7; 8; 9; 10; 0; 11; 1; 2; 12; 6; 4; 3];
  (* the two programs' equality is checked gate by gate on the Python side
     (bridge test section 15): at 13 qubits the circuit-equality oracle
     cannot form the dense operator *)
  pin "wider scrutinee through its case" Review_997349d.guarded_through
    ~wires:9 ~gates:8 ~perm:[4; 5; 6; 7; 8; 0; 2; 3; 1];
  pin "join of a four- and a five-wire arm" Review_997349d.join_arms
    ~wires:10 ~gates:4 ~perm:[5; 6; 7; 8; 9; 0; 1; 2; 3; 4];
  (* review of 49eff07 (2026-12-10): the case's demand on its open selector
     is matched before the continuation's supply is bound (the transport
     precedes the guards) *)
  pin "delayed selector matched to the case's demand" Review_49eff07.delayed_selector
    ~wires:14 ~gates:7 ~perm:[6; 8; 9; 10; 11; 12; 0; 13; 1; 2; 7; 5; 4; 3];
  if !failures = 0 then Printf.printf "ALL CONTINUATION CHECKS PASSED\n%!"
  else begin
    Printf.printf "%d continuation checks FAILED\n%!" !failures;
    exit 1
  end
