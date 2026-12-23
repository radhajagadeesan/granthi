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

(** One physical representation node, one computation per fold. Children
    still contribute once per edge. The caller owns the lifetime of the
    returned function. Only use with results independent of the occurrence. *)
let shared_fold ~var ~unit ~tensor ~plus ~lolli =
  let module Memo = Hashtbl.Make (struct
    type nonrec t = t
    let equal = ( == )
    let hash = Hashtbl.hash
  end) in
  let cache = Memo.create 64 in
  let rec visit t =
    match Memo.find_opt cache t with
    | Some value -> value
    | None ->
        let result = match t with
          | Var i -> var i
          | Unit -> unit ()
          | Tensor (a,b) -> both tensor a b
          | Plus (a,b) -> both plus a b
          | Lolli (a,b) -> both lolli a b in
        Memo.add cache t result;
        result
  and both f a b =
    (* Preserve the child-first, left-to-right table order. *)
    let left = visit a in
    f left (visit b)
  in visit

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
