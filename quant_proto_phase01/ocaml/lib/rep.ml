(** Rep: Canonical representations for monoidal types.

    Types are built from:
    - Var i     : type variable (0-indexed)
    - Unit      : monoidal unit
    - Tensor    : tensor product (⊗)
    - Plus      : monoidal sum (+) -- NOT a coproduct

    These elaborate to the Phase 0-4C core IR.
*)

(** Type representation *)
type t =
  | Var of int
  | Unit
  | Tensor of t * t
  | Plus of t * t
  | Lolli of t * t   (* linear implication A ⊸ B *)

(** Smart constructors *)
let var i = Var i
let unit = Unit
let tensor a b = Tensor (a, b)
let plus a b = Plus (a, b)
let lolli a b = Lolli (a, b)

(** Infix operators for readability *)
let ( *@ ) = tensor
let ( +@ ) = plus

(** Intern immutable type nodes in child-first order. [variable] specifies
    how variable labels are interpreted, and [emit] receives a consecutive
    index and the node with its children replaced by their results.
    Only use this for facts independent of the occurrence. The same
    constructor applied to the same ordered children has the same fact,
    even when different annotations allocated fresh copies.
    Both edges of [Tensor (t,t)] still contribute to its result. *)
let indexed_fold ~(variable : int -> int) ~emit =
  (* The durable index contains only tags and integers. Hashing a whole
     [t] and comparing by physical identity made fresh copies with the
     same prefix accumulate in a single bucket across the entire term. *)
  let facts = Hashtbl.create 64 in
  let intern key node =
    match Hashtbl.find_opt facts key with
    | Some entry -> entry
    | None ->
        let id = Hashtbl.length facts in
        let entry = id, emit id node in
        Hashtbl.add facts key entry;
        entry
  in
  (* A structural key is available only after descending. Keep one recent
     physical shortcut per hash. A collision merely replaces the shortcut.
     For DAGs, a bounded cache alone can expand shared subgraphs exponentially.
     Within a single root, save expensive descents even after a collision. *)
  let recent = Hashtbl.create 64 in
  let module Physical = Hashtbl.Make (struct
    type nonrec t = t
    let equal = ( == )
    let hash = Hashtbl.hash
  end) in
  (* Space versus re-traversal only. No size cutoff affects row identity. *)
  let block = 256 in
  let branch op x y = match op with
    | `Tensor -> `Tensor (x,y)
    | `Plus -> `Plus (x,y)
    | `Lolli -> `Lolli (x,y)
  in
  let rec visit saved t =
    match t with
    | Var i ->
        let leaf = `Var (variable i) in
        intern leaf leaf, 0
    | Unit -> intern `Unit `Unit, 0
    | Tensor (a,b) -> binary saved t `Tensor a b
    | Plus (a,b) -> binary saved t `Plus a b
    | Lolli (a,b) -> binary saved t `Lolli a b
  and binary saved t op a b =
    let hash = Hashtbl.hash t in
    match Hashtbl.find_opt recent hash with
    | Some (node, entry) when node == t -> entry, 0
    | _ ->
        match Physical.find_opt saved t with
        | Some entry -> entry, 0
        | None ->
            let (i,x), left = visit saved a in
            let (j,y), right = visit saved b in
            let entry = intern (branch op i j) (branch op x y) in
            Hashtbl.replace recent hash (t,entry);
            (* Charge only the work not already covered by a saved child.
               A hit costs zero descents. Each checkpoint pays for at least
               [block] binary visits, even on a long one-sided type. *)
            let work = left + right + 1 in
            if work < block then entry, work
            else (Physical.add saved t entry; entry, 0)
  in
  fun root ->
    let (_, value), _ = visit (Physical.create 8) root in
    value

let shared_fold ~var ~unit ~tensor ~plus ~lolli =
  indexed_fold ~variable:Fun.id ~emit:(fun _ -> function
    | `Var i -> var i
    | `Unit -> unit ()
    | `Tensor (a,b) -> tensor a b
    | `Plus (a,b) -> plus a b
    | `Lolli (a,b) -> lolli a b)

(** Count the number of wires (leaves) in a representation. *)
let wire_count t =
  shared_fold ~var:(fun _ -> 1) ~unit:(fun () -> 0)
    ~tensor:( + ) ~plus:( + ) ~lolli:( + ) t

(** Explicit occurrences must be visited in order, including duplicates. *)
let vars t =
  let rec loop acc = function
    | [] -> List.rev acc
    | Var i :: rest -> loop (i :: acc) rest
    | Unit :: rest -> loop acc rest
    | (Tensor (a,b) | Plus (a,b) | Lolli (a,b)) :: rest ->
        loop acc (a :: b :: rest)
  in loop [] [t]

(** Substitute variables according to a mapping *)
let rec subst mapping = function
  | Var i -> (try List.assoc i mapping with Not_found -> Var i)
  | Unit -> Unit
  | Tensor (a, b) -> Tensor (subst mapping a, subst mapping b)
  | Plus (a, b) -> Plus (subst mapping a, subst mapping b)
  | Lolli (a, b) -> Lolli (subst mapping a, subst mapping b)

(** Pretty-print a representation *)
let rec to_string = function
  | Var i -> Printf.sprintf "V%d" i
  | Unit -> "I"
  | Tensor (a, b) -> Printf.sprintf "(%s ⊗ %s)" (to_string a) (to_string b)
  | Plus (a, b) -> Printf.sprintf "(%s + %s)" (to_string a) (to_string b)
  | Lolli (a, b) -> Printf.sprintf "(%s ⊸ %s)" (to_string a) (to_string b)

(** Compute the canonical wire indices for each position in a rep.
    Returns a list of (path, wire_index) pairs where path encodes L/R choices. *)
type path = L | R

let rec wire_positions ?(prefix=[]) ?(offset=0) = function
  | Var _ -> [(List.rev prefix, offset)], offset + 1
  | Unit -> [], offset
  | Tensor (a, b) ->
    let pos_a, next = wire_positions ~prefix:(L :: prefix) ~offset a in
    let pos_b, final = wire_positions ~prefix:(R :: prefix) ~offset:next b in
    pos_a @ pos_b, final
  | Plus (a, b) ->
    let pos_a, next = wire_positions ~prefix:(L :: prefix) ~offset a in
    let pos_b, final = wire_positions ~prefix:(R :: prefix) ~offset:next b in
    pos_a @ pos_b, final
  | Lolli (a, b) ->
    let pos_a, next = wire_positions ~prefix:(L :: prefix) ~offset a in
    let pos_b, final = wire_positions ~prefix:(R :: prefix) ~offset:next b in
    pos_a @ pos_b, final

(** Flatten a Plus tree into leaf summands (left-to-right).
    Non-Plus types return a singleton list. *)
let flatten_plus t =
  let rec loop acc = function
    | [] -> List.rev acc
    | Plus (a,b) :: rest -> loop acc (a :: b :: rest)
    | other :: rest -> loop (other :: acc) rest
  in loop [] [t]

(** Count without materializing the list of summands. *)
let count_summands t =
  let rec loop n = function
    | [] -> n
    | Plus (a,b) :: rest -> loop n (a :: b :: rest)
    | _ :: rest -> loop (n + 1) rest
  in loop 0 [t]

(** True if the top-level node is Plus. *)
let is_plus = function Plus _ -> true | _ -> false

(** Equality check *)
let rec equal a b = match a, b with
  | Var i, Var j -> i = j
  | Unit, Unit -> true
  | Tensor (a1, a2), Tensor (b1, b2) -> equal a1 b1 && equal a2 b2
  | Plus (a1, a2), Plus (b1, b2) -> equal a1 b1 && equal a2 b2
  | Lolli (a1, a2), Lolli (b1, b2) -> equal a1 b1 && equal a2 b2
  | _ -> false
