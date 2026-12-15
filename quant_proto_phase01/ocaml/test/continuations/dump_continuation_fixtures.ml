(* Fixture dumper for the continuation frontend: every program in
   Continuation_programs, emitted by the sealed Source API and serialized by
   the production bridge, so python/tests/test_source_continuations_bridge.py
   judges the terms OCaml actually emits (phase-sensitive, both modes).
   Run from ocaml/:  dune exec test/continuations/dump_continuation_fixtures.exe *)

open Qpl_surface
open Source
open Continuation_programs

let dump path json =
  let oc = open_out path in
  output_string oc json;
  output_string oc "\n";
  close_out oc

let () =
  let dir = "../python/tests/fixtures" in
  let emit name term =
    dump (Filename.concat dir (name ^ ".json"))
      (Bridge.term_to_json (Source.emit term));
    Printf.printf "wrote %s\n%!" name
  in
  (* capture *)
  emit "cont_closed_hzh" closed_hzh;
  emit "cont_neutral_h" neutral_h;
  emit "cont_direct_h" direct_h;
  emit "cont_compose_capture_twist" compose_capture_twist;
  emit "cont_direct_capture_twist" direct_capture_twist;
  (* inverse laws at unequal widths, a zero-width factor, padded codes *)
  emit "cont_resume_of_capture_q_qq_d1" (resume_of_capture Ground.q qq D1.ground);
  emit "cont_capture_of_resume_q_qq_d1" (capture_of_resume Ground.q qq D1.ground);
  emit "cont_resume_of_capture_d1_q_q" (resume_of_capture D1.ground q Ground.q);
  emit "cont_capture_of_resume_d1_q_q" (capture_of_resume D1.ground q Ground.q);
  emit "cont_resume_of_capture_d3_q_d3" (resume_of_capture D3.ground q D3.ground);
  emit "cont_capture_of_resume_d3_q_d3" (capture_of_resume D3.ground q D3.ground);
  emit "cont_resume_of_capture_d3d3_q_d5"
    (resume_of_capture (Ground.tensor D3.ground D3.ground) q D5.ground);
  (* the sealed identity lambda at each law's type: the laws' oracle *)
  emit "cont_identity_x_q_qq_d1" (identity_at (law_x Ground.q qq D1.ground));
  emit "cont_identity_y_q_qq_d1" (identity_at (law_y Ground.q qq D1.ground));
  emit "cont_identity_x_d1_q_q" (identity_at (law_x D1.ground q Ground.q));
  emit "cont_identity_y_d1_q_q" (identity_at (law_y D1.ground q Ground.q));
  emit "cont_identity_x_d3_q_d3" (identity_at (law_x D3.ground q D3.ground));
  emit "cont_identity_y_d3_q_d3" (identity_at (law_y D3.ground q D3.ground));
  emit "cont_identity_x_d3d3_q_d5"
    (identity_at (law_x (Ground.tensor D3.ground D3.ground) q D5.ground));
  (* the family *)
  emit "cont_higher_k" higher_k_data;
  emit "cont_higher_k_capture_derived" higher_k_capture_data;
  emit "cont_e2_forward" (e2_data e2_forward);
  emit "cont_e2_reverse" (e2_data e2_reverse);
  emit "cont_three_nested" three_data;
  emit "cont_indirect" indirect_data;
  emit "cont_right_nested_three" right_nested_three;
  emit "cont_nonliteral_bundle" nonliteral_bundle;
  emit "cont_instrument_arrows" instrument_arrows;
  emit "cont_shadow" shadow;
  (* coherent cases and the named refusal *)
  emit "cont_coherent_k" (coherent_data coherent);
  emit "cont_coherent_phase" (coherent_data coherent_phase);
  emit "cont_coherent_prepared" (coherent_data coherent_prepared);
  emit "cont_coherent_h_one_arm" (coherent_data coherent_h_one_arm);
  emit "cont_coherent_two_interfaces" coherent_two_interfaces;
  emit "cont_coherent_two_data"
    (two_interface_data coherent_two_interfaces Op.h Op.z);
  emit "cont_coherent_opposite" (two_interface_data coherent_opposite Op.h Op.z);
  (* the common boundary contract *)
  emit "cont_d3_family" d3_family;
  emit "cont_two_extras" two_extras_data;
  emit "cont_escaping_extra" escaping_data;
  emit "cont_escaping_reference" escaping_reference_data;
  emit "cont_capture_in_handler" capture_in_handler;
  emit "cont_direct_in_handler" direct_in_handler;
  emit "cont_escaping_to_head" escaping_to_head_data;
  emit "cont_escaping_to_head_reference" escaping_to_head_reference;
  (* composition review *)
  emit "cont_extra_second_case" extra_through_second_case_data;
  emit "cont_extra_second_case_reference" extra_through_second_case_reference;
  emit "cont_extra_on_answer" extra_on_the_answer_data;
  emit "cont_extra_on_answer_reference" extra_on_the_answer_reference;
  emit "cont_capture_two_providers" capture_two_providers;
  emit "cont_direct_two_providers" direct_two_providers;
  (* cut closure *)
  emit "cont_use_extra_on_tag" use_extra_on_tag_data;
  emit "cont_tag_flip_reference" tag_flip_reference_data;
  emit "cont_two_extras_one_cut" two_extras_one_cut_data;
  emit "cont_two_extras_one_cut_reference" two_extras_one_cut_reference_data;
  (* one scoped import of enclosing interfaces across a coherent case *)
  emit "cont_coherent_capture_in_handler_arms" Coherent_cases.capture_term;
  emit "cont_coherent_nested_family_owed_call" Coherent_cases.nested_term;
  (* review of the reference lowering: decision occurrences, arm partition,
     issued frames through composition and the join *)
  emit "cont_review_two_cases_control" Review_1036045.two_cases_control;
  emit "cont_review_two_cases_capture" Review_1036045.two_cases_capture;
  emit "cont_review_grouped_case" Review_1036045.grouped;
  emit "cont_review_dist_twist_ordinary" Review_1036045.dist_twist_ordinary;
  emit "cont_review_dist_twist_capture" Review_1036045.dist_twist_capture;
  emit "cont_review_join_frame" Review_1036045.join_frame;
  (* review of 3d87cc9: legal words select the typed arm, the scrutinee's
     issued chart through the case, the issued chart at a cut and a port *)
  emit "cont_review_right_grouped" Review_3d87cc9.right_grouped;
  emit "cont_review_scrutinee_frame" Review_3d87cc9.scrutinee_frame;
  emit "cont_review_receipt_frame" Review_3d87cc9.receipt_frame;
  (* review of 6222814: the face at a compound connection; the shared
     context of two binders in a right-grouped case *)
  emit "cont_review_composite_frame" Review_6222814.composite_frame;
  emit "cont_review_shared_case" Review_6222814.shared_case;
  (* review of bfe4cb9 / architecture audit: the projection follows the
     producer's wire selection, the common register of a cut, the one-label
     datatype case *)
  emit "cont_review_joint_projection" Review_bfe4cb9.joint_projection;
  emit "cont_review_common_carrier" Review_bfe4cb9.common_carrier;
  emit "cont_review_one_label_plain" Review_bfe4cb9.one_label_plain;
  emit "cont_review_one_label_capture" Review_bfe4cb9.one_label_capture;
  (* review of e0d2b16: the common carrier in either direction, a wider
     issued result, the scrutinee's path when the arm returns a sum *)
  emit "cont_review_wide_producer" Review_e0d2b16.wide_producer;
  emit "cont_review_wide_egress" Review_e0d2b16.wide_egress;
  emit "cont_review_sum_result_case_capture" Review_e0d2b16.sum_result_case_capture;
  emit "cont_review_sum_result_case_control" Review_e0d2b16.sum_result_case_control;
  (* review of 997349d: the matched cut through a deferred answer, a wider
     scrutinee's through path, both arms of a join *)
  emit "cont_review_open_answer_capture" Review_997349d.open_answer_capture;
  emit "cont_review_open_answer_direct" Review_997349d.open_answer_direct;
  emit "cont_review_guarded_through" Review_997349d.guarded_through;
  emit "cont_review_join_arms" Review_997349d.join_arms;
  (* review of 49eff07: a case's guards planned on a selector supplied later
     in another chart of the same span *)
  emit "cont_review_delayed_selector" Review_49eff07.delayed_selector;
  emit "cont_review_branch_local_family" Review_6e10a24.branch_local_family;
  emit "cont_review_open_join_wide" Review_6e10a24.open_join_wide;
  emit "cont_review_open_join_equal" Review_6e10a24.open_join_equal;
  emit "cont_review_guarded_receipt" Review_6e10a24.guarded_receipt;
  (* continuation-valued coherent case *)
  emit "cont_casepar_bool_h" Casepar.bool_h;
  emit "cont_casepar_shared" Casepar.shared;
  emit "cont_casepar_padded" Casepar.padded;
  emit "cont_casepar_sink_flip" Casepar.sink_flip;
  emit "cont_casepar_wider_selector" Casepar.wider_selector;
  emit "cont_casepar_deep" Casepar.deep;
  emit "cont_casepar_nested_sink" Casepar.nested_sink;
  emit "cont_casepar_unit_result" Casepar.unit_result;
  (* Declared-datatype coherent switching over shared function values. *)
  emit "cont_datatype_switch_abstract" Datatype_switch.abstract;
  emit "cont_datatype_switch_partial" Datatype_switch.partial;
  emit "cont_datatype_switch_closed" Datatype_switch.closed;
  emit "cont_datatype_switch_interference" Datatype_switch.interference;
  emit "cont_datatype_switch_padded" Datatype_switch.padded
