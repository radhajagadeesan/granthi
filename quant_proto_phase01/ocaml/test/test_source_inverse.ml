open Qpl_surface
open Source

let emit_op op = emit (Op.value op)

let compile ~rewrite label term =
  match Bridge.compile ~rewrite term with
  | Bridge.CompileOk (perm, gates) -> (perm, gates)
  | Bridge.CompileError error -> failwith (label ^ " failed to compile: " ^ error)

let expect_gates label term ~original ~rewritten =
  let original_perm, original_gates = compile ~rewrite:false label term in
  let rewritten_perm, rewritten_gates = compile ~rewrite:true label term in
  if original_gates <> original || rewritten_gates <> rewritten then
    failwith (Printf.sprintf "%s has %d/%d gates, expected %d/%d"
                label original_gates rewritten_gates original rewritten);
  if original_perm <> rewritten_perm then
    failwith (label ^ " changed its output wire order")

let expect_circuit label term oracle =
  match Bridge.eq_circ term oracle with
  | Bridge.EqCircOk (true, fidelity) when fidelity > 0.999999 -> ()
  | Bridge.EqCircOk (_, fidelity) ->
      failwith (Printf.sprintf "%s differs from its oracle (fidelity %f)"
                  label fidelity)
  | Bridge.EqCircError error -> failwith (label ^ ": " ^ error)

let forward = Op.compose Op.h Op.s

let sealed_forward =
  Op.seal ~domain:q ~codomain:q
    (lam q q
       { run_lam = fun x -> Op.apply Op.s (Op.apply Op.h (use x)) })

let inverse_oracle =
  let open Bridge in
  let qubit = Rep.var 0 in
  TLam ("x", qubit, qubit, TSeq (TVar ("x", qubit), TSeq (TSdg 0, TH 0)))

let () =
  let inverse = emit_op (Op.inverse forward) in
  let sealed_inverse = emit_op (Op.inverse sealed_forward) in
  expect_gates "inverse of H then S" inverse ~original:2 ~rewritten:2;
  expect_gates "inverse of sealed H then S" sealed_inverse ~original:2 ~rewritten:2;
  expect_circuit "inverse gate order" inverse inverse_oracle;
  expect_circuit "sealed inverse gate order" sealed_inverse inverse_oracle;
  let repeated = Op.with_representation Op.s Op.h in
  let term = emit_op (Op.compose repeated repeated) in
  (* Fusion exposes H followed by its inverse. The whole scope cancels. *)
  expect_gates "adjacent involutive scopes" term ~original:6 ~rewritten:0;
  let identity = emit_op (Op.id q) in
  expect_circuit "adjacent involutive scopes" term identity;
  (* A zero-gate circuit can still have a phase or a pending permutation. *)
  (match Bridge.compile_framed ~rewrite:true term, Bridge.compile_framed identity with
   | Bridge.FramedOk actual, Bridge.FramedOk expected when actual = expected -> ()
   | Bridge.FramedError e, _ | _, Bridge.FramedError e -> failwith e
   | _ -> failwith "Cancelled scopes changed the identity frame or phase");
  (* With distinct actions only the middle change of representation cancels. *)
  let mixed = emit_op (Op.compose repeated (Op.with_representation Op.s Op.x)) in
  expect_gates "adjacent representation scopes" mixed ~original:6 ~rewritten:4;
  expect_circuit "adjacent representation scopes" mixed
    (emit_op (Op.with_representation Op.s (Op.compose Op.h Op.x)));
  expect_circuit "negative power" (emit_op (Op.power (-2) Op.s)) (emit_op Op.z);
  expect_gates "zero power" (emit_op (Op.power 0 Op.s)) ~original:0 ~rewritten:0

module Bit =
  Datatype.Make (struct
    type tail = Datatype.n1
    let name = "inverse_test_bit"
    let labels = Datatype.("Zero" @: "One" @: VNil)
  end) ()

let () =
  let swap = Bit.permute Datatype.(1 @: 0 @: VNil) in
  let forward = Op.tensor swap (Op.id q) in
  let select first second = Bit.select ~target:P.q Datatype.(first @: second @: VNil) in
  let scoped_select = emit_op (Op.with_representation forward (select Op.h Op.x)) in
  ignore (compile ~rewrite:false "selector in a representation scope" scoped_select);
  ignore (compile ~rewrite:true "selector in a representation scope" scoped_select);
  expect_circuit "selector with reversed labels" scoped_select (emit_op (select Op.x Op.h))

let host_scope = Op.with_representation (Op.compose Op.h Op.s) Op.x

let%source controlled_scope (inputs : (qbool, q) tensor) =
  let (tag, x) = split inputs in
  case tag ~zero:x ~one_:(host_scope x)

let controlled_commands ~rewrite term =
  let request = Printf.sprintf
      {|{"type":"compile","term":%s,"rewrite":%b,"show_gates":true,"include_frames":false}|}
      (Bridge.term_to_json term) rewrite in
  let response = Bridge.call_bridge request in
  match Bridge.find_bool "success" response, Bridge.find_string "circuit_text" response with
  | Some true, Some circuit ->
      let controlled = Str.regexp "  C[A-Za-z]+ q\\[" in
      let rec count from =
        match Str.search_forward controlled circuit from with
        | at -> 1 + count (at + 1)
        | exception Not_found -> 0
      in
      count 0
  | _ -> failwith ("Could not inspect the Boolean case: " ^ response)

let () =
  let term = emit controlled_scope in
  expect_gates "Boolean case scope" term ~original:5 ~rewritten:5;
  if controlled_commands ~rewrite:false term <> 5 ||
     controlled_commands ~rewrite:true term <> 1 then
    failwith "The Boolean case should control only the body after scope hoisting"

let%source first_h (input : (q, q) tensor) =
  let (a, b) = split input in
  (h a, b)

let () =
  let pair = S.tensor q q in
  let sealed_h = Op.seal ~domain:pair ~codomain:pair first_h in
  let first op = Op.tensor op (Op.id q) in
  let common = Bit.select ~target:(P.tensor P.q P.q)
      Datatype.(Op.compose sealed_h (first Op.x) @:
                Op.compose sealed_h (first Op.z) @: VNil) in
  let hoisted =
    Op.compose (Op.tensor (Op.id Bit.s) (first Op.h))
      (Bit.select ~target:(P.tensor P.q P.q) Datatype.(first Op.x @: first Op.z @: VNil))
  in
  let focus () = Op.tensor sealed_h (Op.id q) in
  let scope body = Op.with_representation (focus ())
      (Op.tensor (first body) (Op.id q)) in
  expect_gates "sealed inverse round trip"
    (emit_op (Op.compose sealed_h (Op.inverse sealed_h))) ~original:2 ~rewritten:0;
  expect_circuit "selector with sealed common prefix" (emit_op common) (emit_op hoisted);
  expect_gates "selector with sealed common prefix"
    (emit_op common) ~original:6 ~rewritten:3;
  expect_gates "separately built representation scopes"
    (emit_op (Op.compose (scope Op.x) (scope Op.z))) ~original:6 ~rewritten:4

let%source move_h (input : (q, q) tensor) =
  let (a, b) = split input in
  (h b, a)

let () =
  let q2 = S.tensor q q in
  let moving = Op.seal ~domain:q2 ~codomain:q2 move_h in
  let staying = Op.seal ~domain:q2 ~codomain:q2 first_h in
  let zi = Op.tensor Op.z (Op.id q) in
  let row op = Op.tensor op (Op.id q2) in
  let col op = Op.tensor (Op.id q2) op in
  let term =
    emit_op
      (Op.compose
         (Op.compose (row (Op.with_representation moving zi)) (col staying))
         (row zi))
  in
  (* Conjugating Z on the first wire by move_h gives X on the second. *)
  let oracle =
    emit_op (Op.tensor (Op.tensor Op.z Op.x) (Op.tensor Op.h (Op.id q)))
  in
  let label = "representation scope composed across row and column cuts" in
  expect_circuit label term oracle;
  List.iter
    (fun rewrite ->
      let perm, gates = compile ~rewrite label term in
      if gates <> 5 || perm.Bridge.new_to_old <> [4; 5; 6; 7; 0; 1; 2; 3] then
        failwith (Printf.sprintf "%s changed its gates or route (rewrite=%b)"
                    label rewrite))
    [false; true]

(* Expose the operand by twisting it past a two-cell store. The three
   spellings of identity below exercise different stage boundaries. The
   joined ingress covers a product, but its rows are in another order. *)
let%source exchange_first (arg : ((q, q) tensor, q) tensor) =
  let ((a, b), x) = split arg in
  ((x, b), a)

let () =
  let ( >> ) = Op.compose in
  let store = S.tensor q q in
  let state = S.tensor store q in
  let expose = Op.twist store q in
  let edit = expose >> Op.tensor Op.h (Op.id store) >> Op.inverse expose in
  let exchange = Op.seal ~domain:state ~codomain:state exchange_first in
  let left f = Op.tensor f (Op.id q) in
  let swap = Op.twist q q in
  let step = exchange >> left (Op.inverse (swap >> swap))
             >> left (Op.inverse swap >> swap) in
  let applied op =
    match emit_op op with
    | Bridge.TLam (_, dom, _, _) as lam -> Bridge.TApply (lam, Bridge.TId dom)
    | _ -> failwith "expected a sealed operation"
  in
  let term = applied (edit >> step >> Op.inverse step >> Op.inverse edit) in
  let label = "permutation lens across an inverse pair" in
  expect_circuit label term (applied (Op.id state));
  List.iter (fun rewrite -> ignore (compile ~rewrite label term)) [false; true]
