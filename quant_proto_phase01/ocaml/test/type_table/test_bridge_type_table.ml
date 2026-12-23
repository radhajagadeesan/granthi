open Qpl_surface

let () =
  let open Bridge in
  let qq = Rep.Tensor (Rep.var 0, Rep.var 1) in
  let id = TId qq in
  assert (term_to_json id =
    {|{"node": "Id", "ty": {"node": "Ten", "left": {"node": "Q"}, "right": {"node": "Q"}}}|});
  assert (term_for_transport id =
    {|{"format":"granthi.types.v1","types":[["Q"],["Ten",0,0]],"term":{"node": "Id", "ty": 1}}|});
  assert (term_for_transport (TH 0) = term_to_json (TH 0));
  (* Independently constructed but structurally equal types share an entry.
     Both term occurrences and the original variable erasure are retained. *)
  let pair = TPair (id, TId (Rep.Tensor (Rep.var 3, Rep.var 2))) in
  assert (term_for_transport pair =
    {|{"format":"granthi.types.v1","types":[["Q"],["Ten",0,0]],"term":{"node": "Pair", "fst": {"node": "Id", "ty": 1}, "snd": {"node": "Id", "ty": 1}}}|});
  let rec doubled n t =
    if n = 0 then t else doubled (n - 1) (Rep.Tensor (t, t)) in
  let big = TId (doubled 24 qq) in
  assert (String.length (term_for_transport big) < 600);
  assert (term_for_transport id = term_for_transport (TId qq))

let () =
  (* Non-sibling sharing. The two immediate children are always different. *)
  let q = Rep.var 1 in
  let rec fork n t =
    if n = 0 then t
    else fork (n - 1) (Rep.Tensor (Rep.Plus (t, q), Rep.Lolli (q, t))) in
  let shared = fork 25 q in
  let calls = ref 0 in
  let add x y = incr calls; x + y in
  let count = Rep.shared_fold ~var:(fun _ -> 1) ~unit:(fun () -> 0)
    ~tensor:add ~plus:add ~lolli:add in
  let n = count shared in
  assert (n = 3 * (1 lsl 25) - 2 && n = Rep.wire_count shared);
  assert (count shared = n && !calls = 75);
  let id = Bridge.TId shared in
  assert (String.length (Bridge.term_for_transport (Bridge.TPair (id, id))) < 2200);
  let p = Rep.Plus (Rep.Plus (q, Rep.Unit), q) in
  assert (Rep.vars p = [1; 1]);
  assert (Rep.flatten_plus p = [q; Rep.Unit; q] && Rep.count_summands p = 3)
