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

let () =
  (* Thousands of freshly allocated subtrees with the same prefix used to
     pile up in the physical-identity table. Count work, without a clock. *)
  let rec fresh i = function
    | 0 -> Rep.Var i
    | n -> Rep.Tensor (Rep.Var 0, fresh i (n - 1))
  in
  let leaves = ref 0 and branches = ref 0 in
  let combine a b = incr branches; a + b in
  let fold = Rep.shared_fold
    ~var:(fun i -> incr leaves; i + 1) ~unit:(fun () -> 0)
    ~tensor:combine ~plus:combine ~lolli:combine in
  for i = 1 to 1024 do
    assert (fold (fresh (i mod 2) 512) = 513 + i mod 2)
  done;
  assert (!leaves = 2 && !branches = 1024);
  (* Variable labels matter for facts but are erased by the transport.
     The full annotation is shared, while both term nodes remain. *)
  let id i = Bridge.TId (fresh i 512) in
  let pair = Bridge.TPair (id 0, id 1) in
  let packed = Bridge.term_for_transport pair in
  let suffix = {|{"node": "Pair", "fst": {"node": "Id", "ty": 512}, "snd": {"node": "Id", "ty": 512}}}|} in
  assert (String.ends_with ~suffix packed);
  assert (String.length packed < 10000)

let () =
  (* Alternate two equal-prefix DAGs. A last-seen shortcut by itself would
     evict the other sibling repeatedly. Count leaf requests before interning,
     so exponential descent fails quickly even if every output row is shared. *)
  let rec diamond n a b =
    if n = 0 then a,b
    else diamond (n - 1) (Rep.Tensor (a,b)) (Rep.Tensor (b,a))
  in
  let a,b = diamond 35 (Rep.Var 1) (Rep.Var 2) in
  let requests = ref 0 and rows = ref 0 in
  let variable i = incr requests; assert (!requests < 100_000); i in
  let emit id node =
    assert (id = !rows);
    incr rows;
    match node with
    | `Var i -> i
    | `Unit -> 0
    | `Tensor (l,r) | `Plus (l,r) | `Lolli (l,r) -> l + r
  in
  let fold = Rep.indexed_fold ~variable ~emit in
  assert (fold (Rep.Plus (a,b)) = 3 * (1 lsl 35));
  assert (!rows = 73)

let () =
  (* Same children in reverse order, different constructors, and a
     completely fresh export. No alias through hash, scope, or erasure. *)
  let open Bridge in
  let q = Rep.Var 7 and u = Rep.Unit in
  let ty = Rep.Tensor (Rep.Tensor (Rep.Plus (q,u), Rep.Plus (u,q)),
                       Rep.Tensor (Rep.Tensor (q,u), Rep.Lolli (q,u))) in
  assert (term_for_transport (TId ty) =
          {|{"format":"granthi.types.v1","types":[["Q"],["Unit"],["Plus",0,1],["Plus",1,0],["Ten",2,3],["Ten",0,1],["Arrow",0,1],["Ten",5,6],["Ten",4,7]],"term":{"node": "Id", "ty": 8}}|});
  assert (term_for_transport (TId u) =
          {|{"format":"granthi.types.v1","types":[["Unit"]],"term":{"node": "Id", "ty": 0}}|})
