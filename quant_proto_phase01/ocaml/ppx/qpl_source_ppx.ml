(* Ergonomic frontend for the sealed Source calculus.

   [let%source] bindings written in ordinary OCaml syntax elaborate into the
   sealed [Qpl_surface.Source] combinators.  The rewriter is a SEMANTIC
   compiler component: the sealed GADT re-checks typing, linearity, context
   partitioning and the first-order control restriction, but it cannot know the
   user's intent, so this frontend is validated by positive expansion and
   circuit-equivalence tests against handwritten sealed oracles.

   TYPE/WITNESS ACQUISITION RULE (explicit; nothing is deferred to OCaml
   inference, which runs after this rewriter):

   - every Source parameter carries an annotation in the sealed type
     grammar: [q], [qbool], [('a,'b) tensor], [('a,'b) plus],
     [('a,'b) lolli], a datatype path [M.t], or a type variable ['v];
   - every type variable used in Source annotations must be introduced by
     an explicit leading witness parameter [(a : 'v P.t)], [(a : 'v S.t)]
     or [(a : 'v Ground.t)].  It is emitted as an ordinary, visible OCaml
     parameter of the generated value; there are no hidden arguments.  The
     witness KIND is what the rewriter knows about the variable: Ground
     evidence serves every site, P evidence every first-order site, S
     evidence every general site, including a sum payload. An S variable
     at a control site and a P variable at a ground site (a handled interface's argument, a
     handle body's result) are rejected here, before OCaml inference;
   - result types are computed bottom-up by the Source typing rules from
     those annotations (application peels [lolli], tuples build [tensor],
     [split] projects a [tensor], [case] yields [(qbool, branch) tensor]).
     An explicit [: ty] result annotation is accepted and checked; it is
     REQUIRED whenever the walker cannot determine a leaf type;
   - host operations: the primitive gate names [h s t x y z cx h_bool not_bool]
     have built-in types; any other host identifier applied inside a
     source body must denote a certified endomorphism [('a,'a) op] and its
     result type is its argument's type.  A non-endomorphism host
     operation (a distributor, a coherence) is applied with an explicit,
     located annotation in function position:
       ((host_op : (dom, cod) lolli) argument)
     The annotation fixes the domain and codomain before OCaml inference
     runs; the sealed GADT still re-checks the certified op against both.

   Continuations: [let%handle f = u and g = v in body] binds the stripped
   interfaces F_i = A_i ⊸ B_i of providers u_i : A_i ⊸ (B_i ⊗ K_i) in the
   body (the right-hand sides see the ORIGINAL environment, the body the
   fresh interfaces) and lowers to one sealed [Family.run] over the
   left-associated descriptor, with the body as a lambda over the
   left-associated interface tensor; the result is C ⊗ Ktree.  A_i and C
   must be ground.  [let (a, ((k1, k2), k3)) = split e in ...] projects a
   nested tensor pattern through nested sealed eliminations.

   Reconstructing matches [Left x -> Left e | Right y -> Right f]
   map the payloads of a binary sum and share the outside context.
   Coherent cases share the complete nominal branch context:
   - [case b ~zero:e0 ~one_:e1]      over a [qbool] scrutinee;
   - [case s ~left_:el ~right_:er]   over an [('a,'b) plus] scrutinee.
   [case] pairs the through scrutinee [B] with a first-order branch result
   [A]. [casepar] uses the same label forms, accepts general [A], and
   returns [(B -o one) -o A]. Each lowers to its sealed combinator or its
   [*0] clause when the shared branch context is empty.

   The rewriter never writes files; use the standalone driver to display
   the expansion. *)

open Ppxlib
module Ab = Ast_builder.Default

let src_mod = ["Qpl_surface"; "Source"]

let lid_of_path path last =
  match path @ [last] with
  | [] -> assert false
  | first :: rest ->
      List.fold_left (fun acc x -> Ldot (acc, x)) (Lident first) rest

let src_ident ~loc names last =
  Ab.pexp_ident ~loc { txt = lid_of_path (src_mod @ names) last; loc }

let err ~loc fmt = Location.raise_errorf ~loc fmt

(* ------------------------------------------------------------------ *)
(* Datatypes declared in this compilation unit                          *)
(* ------------------------------------------------------------------ *)

(* module name -> constructors in declaration order; reset per file *)
let declared_datatypes : (string * string list) list ref = ref []

let find_datatype module_name =
  List.assoc_opt module_name !declared_datatypes

let constructor_owner ctor =
  List.find_opt (fun (_, ctors) -> List.mem ctor ctors) !declared_datatypes

let datatype_lid path =
  Ldot (Ldot (Ldot (Lident "Qpl_surface", "Source"), "Datatype"), path)

let rec vector_of ~loc = function
  | [] -> Ast_builder.Default.pexp_construct ~loc
            { txt = datatype_lid "VNil"; loc } None
  | head :: rest ->
      Ast_builder.Default.pexp_construct ~loc
        { txt = datatype_lid "VCons"; loc }
        (Some (Ast_builder.Default.pexp_tuple ~loc
                 [ head; vector_of ~loc rest ]))

(* ------------------------------------------------------------------ *)
(* The sealed type grammar, as parsed from annotations                  *)
(* ------------------------------------------------------------------ *)

type sty =
  | TOne
  | TQ
  | TQBool
  | TTensor of sty * sty
  | TPlus of sty * sty
  | TLolli of sty * sty
  | TVar of string
  | TData of Longident.t * Location.t   (* module path M, from M.t *)

(* witness kinds: what the rewriter knows about a type variable *)
type wkind = WGround | WP | WS

(* witness environment: type variable -> (OCaml identifier, kind) *)
type wenv = (string * (string * wkind)) list

let kind_name = function
  | WGround -> "Ground.t"
  | WP -> "P.t"
  | WS -> "S.t"

(* First-order data: no function space anywhere, and no type variable whose
   only evidence is general Source evidence (S.t).  A variable without any
   witness is left to the witness lookup to report. *)
let rec first_order (wenv : wenv) = function
  | TQ | TQBool | TData _ -> true
  | TVar v -> (
      match List.assoc_opt v wenv with
      | Some (_, WS) -> false
      | Some (_, (WGround | WP)) | None -> true)
  | TTensor (a, b) | TPlus (a, b) -> first_order wenv a && first_order wenv b
  | TOne | TLolli _ -> false

let rec not_first_order_reason (wenv : wenv) = function
  | TLolli _ -> Some "contains a function space"
  | TOne -> Some "has only a general Source witness"
  | TVar v -> (
      match List.assoc_opt v wenv with
      | Some (name, WS) ->
          Some
            (Printf.sprintf
               "has only general Source evidence (%s : '%s S.t), not a \
                first-order witness"
               name v)
      | _ -> None)
  | TTensor (a, b) | TPlus (a, b) -> (
      match not_first_order_reason wenv a with
      | Some _ as r -> r
      | None -> not_first_order_reason wenv b)
  | TQ | TQBool | TData _ -> None

let rec sty_equal a b =
  match a, b with
  | TOne, TOne | TQ, TQ | TQBool, TQBool -> true
  | TTensor (a1, a2), TTensor (b1, b2)
  | TPlus (a1, a2), TPlus (b1, b2)
  | TLolli (a1, a2), TLolli (b1, b2) ->
      sty_equal a1 b1 && sty_equal a2 b2
  | TVar v, TVar w -> String.equal v w
  | TData (m, _), TData (n, _) ->
      String.equal (Longident.name m) (Longident.name n)
  | _ -> false

let rec sty_to_string = function
  | TOne -> "one"
  | TQ -> "q"
  | TQBool -> "qbool"
  | TTensor (a, b) ->
      Printf.sprintf "(%s, %s) tensor" (sty_to_string a) (sty_to_string b)
  | TPlus (a, b) ->
      Printf.sprintf "(%s, %s) plus" (sty_to_string a) (sty_to_string b)
  | TLolli (a, b) ->
      Printf.sprintf "(%s, %s) lolli" (sty_to_string a) (sty_to_string b)
  | TVar v -> "'" ^ v
  | TData (m, _) -> Longident.name m ^ ".t"

let tail_ident = function
  | Lident name -> name
  | Ldot (_, name) -> name
  | Lapply _ -> ""

let rec parse_ty ~(wenv : wenv) (ct : core_type) : sty =
  let loc = ct.ptyp_loc in
  match ct.ptyp_desc with
  | Ptyp_var v -> TVar v
  | Ptyp_constr ({ txt; _ }, args) -> (
      match tail_ident txt, args with
      | "one", [] -> TOne
      | "q", [] -> TQ
      | "qbool", [] -> TQBool
      | "tensor", [a; b] -> TTensor (parse_ty ~wenv a, parse_ty ~wenv b)
      | "plus", [a; b] -> TPlus (parse_ty ~wenv a, parse_ty ~wenv b)
      | "lolli", [a; b] -> TLolli (parse_ty ~wenv a, parse_ty ~wenv b)
      | "t", [] -> (
          match txt with
          | Ldot (m, _) -> TData (m, loc)
          | _ ->
              err ~loc
                "Source: a datatype annotation must be a module path M.t")
      | _ ->
          err ~loc
            "Source: unknown type %s; the sealed grammar is q, qbool, \
             ('a,'b) tensor, ('a,'b) plus, ('a,'b) lolli, a datatype M.t, \
             or a witness type variable"
            (tail_ident txt))
  | _ -> err ~loc "Source: unsupported type syntax in a Source annotation"

let module_ident ~loc m last =
  Ab.pexp_ident ~loc { txt = Ldot (m, last); loc }

let unknown_variable ~loc v =
  err ~loc
    "Source: type variable '%s needs an explicit witness parameter (name : \
     '%s P.t), (name : '%s S.t) or (name : '%s Ground.t) before the Source \
     parameters"
    v v v v

(* first-order evidence: Ground converts outward, P is itself, S is refused *)
let rec p_wit ~loc (wenv : wenv) = function
  | TOne -> err ~loc "Source: one has only a general Source witness"
  | TQ -> src_ident ~loc ["P"] "q"
  | TQBool -> src_ident ~loc ["P"] "qbool"
  | TTensor (a, b) ->
      [%expr
        [%e src_ident ~loc ["P"] "tensor"]
          [%e p_wit ~loc wenv a] [%e p_wit ~loc wenv b]]
  | TPlus (a, b) ->
      [%expr
        [%e src_ident ~loc ["P"] "plus"]
          [%e p_wit ~loc wenv a] [%e p_wit ~loc wenv b]]
  | TVar v -> (
      match List.assoc_opt v wenv with
      | Some (name, WP) -> Ab.evar ~loc name
      | Some (name, WGround) ->
          [%expr [%e src_ident ~loc ["Ground"] "to_p"] [%e Ab.evar ~loc name]]
      | Some (name, WS) ->
          err ~loc
            "Source: '%s has only general Source evidence (%s : '%s S.t), \
             which is not first-order evidence; this site needs (%s : '%s \
             P.t) or (%s : '%s Ground.t)"
            v name v name v name v
      | None -> unknown_variable ~loc v)
  | TData (m, _) -> module_ident ~loc m "p"
  | TLolli _ as t ->
      err ~loc
        "Source: %s is not first-order, so it has no P witness"
        (sty_to_string t)

(* general Source evidence: every kind converts *)
let rec s_wit ~loc (wenv : wenv) = function
  | TOne -> src_ident ~loc ["S"] "one"
  | TQ -> src_ident ~loc [] "q"
  | TQBool -> src_ident ~loc [] "qbool"
  | TTensor (a, b) ->
      [%expr
        [%e src_ident ~loc ["S"] "tensor"]
          [%e s_wit ~loc wenv a] [%e s_wit ~loc wenv b]]
  | TLolli (a, b) ->
      [%expr
        [%e src_ident ~loc ["S"] "lolli"]
          [%e s_wit ~loc wenv a] [%e s_wit ~loc wenv b]]
  | TVar v -> (
      match List.assoc_opt v wenv with
      | Some (name, WS) -> Ab.evar ~loc name
      | Some (name, WP) ->
          [%expr [%e src_ident ~loc ["S"] "data"] [%e Ab.evar ~loc name]]
      | Some (name, WGround) ->
          [%expr [%e src_ident ~loc ["Ground"] "to_s"] [%e Ab.evar ~loc name]]
      | None -> unknown_variable ~loc v)
  | TPlus (a,b) ->
      [%expr [%e src_ident ~loc ["S"] "plus"]
         [%e s_wit ~loc wenv a] [%e s_wit ~loc wenv b]]
  | TData _ as t ->
      [%expr [%e src_ident ~loc ["S"] "data"] [%e p_wit ~loc wenv t]]

let ground_grammar =
  "q, qbool, a declared datatype M.t, a tensor of these, or a type \
   variable with (name : 'v Ground.t) evidence"

(* ground evidence: q, qbool, declared datatypes, tensors of these, and a
   variable introduced with Ground.t; P or S evidence is insufficient *)
let rec g_wit ~loc ~what (wenv : wenv) t =
  let refuse detail =
    err ~loc "Source: %s must be ground data (%s), but %s %s"
      what ground_grammar (sty_to_string t) detail
  in
  match t with
  | TQ -> src_ident ~loc ["Ground"] "q"
  | TQBool -> src_ident ~loc ["Ground"] "qbool"
  | TTensor (a, b) ->
      [%expr
        [%e src_ident ~loc ["Ground"] "tensor"]
          [%e g_wit ~loc ~what wenv a] [%e g_wit ~loc ~what wenv b]]
  | TData (m, _) -> module_ident ~loc m "ground"
  | TVar v -> (
      match List.assoc_opt v wenv with
      | Some (name, WGround) -> Ab.evar ~loc name
      | Some (name, kind) ->
          refuse
            (Printf.sprintf
               "has only %s evidence (%s : '%s %s); a ground site needs (%s \
                : '%s Ground.t)"
               (match kind with WP -> "first-order" | _ -> "general Source")
               name v (kind_name kind) name v)
      | None -> unknown_variable ~loc v)
  | TOne -> refuse "is the unit type"
  | TPlus _ -> refuse "is a sum (first-order data, but not ground)"
  | TLolli _ -> refuse "is a function space"

(* ------------------------------------------------------------------ *)
(* Binders, contexts, and uses-witness synthesis                        *)
(* ------------------------------------------------------------------ *)

type binder = {
  stamp : int;
  ml_name : string;
  bty : sty;
  bloc : Location.t;
}

(* a context is a binder list, innermost (highest stamp) first *)
type ctx = binder list

let counter = ref 0

let fresh_stamp () =
  incr counter;
  !counter

(* deterministic ordered interleaving of two disjoint stamped contexts;
   returns the UL/UR/U0 evidence and the merged context *)
let route ~loc (left : ctx) (right : ctx) : expression * ctx =
  let ctor name arg =
    Ab.pexp_construct ~loc { txt = lid_of_path src_mod name; loc } arg
  in
  let u0 = ctor "U0" None in
  let ul e = ctor "UL" (Some e) in
  let ur e = ctor "UR" (Some e) in
  let rec go l r =
    match l, r with
    | [], [] -> u0, []
    | lb :: _ltl, rb :: _ when lb.stamp = rb.stamp ->
        err ~loc
          "Source: variable %s is used on both sides here; a linear \
           variable is consumed exactly once"
          lb.ml_name
    | lb :: ltl, (rb :: _ as r) when lb.stamp > rb.stamp ->
        let rest, merged = go ltl r in
        ul rest, lb :: merged
    | lb :: ltl, [] ->
        let rest, merged = go ltl [] in
        ul rest, lb :: merged
    | l, rb :: rtl ->
        let rest, merged = go l rtl in
        ur rest, rb :: merged
  in
  go left right

let ctx_names ctx = String.concat ", " (List.map (fun b -> b.ml_name) ctx)

(* ------------------------------------------------------------------ *)
(* Host operations                                                      *)
(* ------------------------------------------------------------------ *)

let builtin_ops =
  [
    "h", ("h", TLolli (TQ, TQ));
    "s", ("s", TLolli (TQ, TQ));
    "t", ("t", TLolli (TQ, TQ));
    "x", ("x", TLolli (TQ, TQ));
    "y", ("y", TLolli (TQ, TQ));
    "z", ("z", TLolli (TQ, TQ));
    "cx", ("cx", TLolli (TTensor (TQ, TQ), TTensor (TQ, TQ)));
    "h_bool", ("h_bool", TLolli (TQBool, TQBool));
    "not_bool", ("not_bool", TLolli (TQBool, TQBool));
  ]

(* ------------------------------------------------------------------ *)
(* Elaboration                                                          *)
(* ------------------------------------------------------------------ *)

type env = (string * binder) list

let op_apply ~loc op_expr arg =
  [%expr [%e src_ident ~loc ["Op"] "apply"] [%e op_expr] [%e arg]]

let rec elab (wenv : wenv) (env : env) (e : expression) :
    expression * ctx * sty =
  let loc = e.pexp_loc in
  match e.pexp_desc with
  | Pexp_ident { txt = Lident name; _ } -> (
      match List.assoc_opt name env with
      | Some b ->
          let use = src_ident ~loc [] "use" in
          [%expr [%e use] [%e Ab.evar ~loc b.ml_name]], [b], b.bty
      | None ->
          err ~loc
            "Source: %s is not bound in this source expression; host \
             operations are used in application position"
            name)
  | Pexp_constraint (inner, ct) ->
      let annotated = parse_ty ~wenv ct in
      let inner', ctx, ty = elab wenv env inner in
      if not (sty_equal annotated ty) then
        err ~loc
          "Source: this expression has type %s but is annotated %s"
          (sty_to_string ty) (sty_to_string annotated);
      inner', ctx, ty
  | Pexp_tuple [ e1; e2 ] ->
      let e1', c1, t1 = elab wenv env e1 in
      let e2', c2, t2 = elab wenv env e2 in
      let uses, merged = route ~loc c1 c2 in
      ( [%expr [%e src_ident ~loc [] "pair"] [%e e1'] [%e e2'] [%e uses]],
        merged,
        TTensor (t1, t2) )
  | Pexp_tuple _ ->
      err ~loc "Source: tensors are binary; nest pairs explicitly"
  | Pexp_let
      ( Nonrecursive,
        [ { pvb_pat = { ppat_desc = Ppat_tuple [ lp; rp ]; _ } as pat;
            pvb_expr = producer_call; _ } ],
        body ) ->
      check_pattern_leaves pat;
      elab_split wenv env ~loc lp rp producer_call body
  | Pexp_extension ({ txt = "handle"; loc = ext_loc }, payload) ->
      elab_handle wenv env ~loc ~ext_loc payload
  | Pexp_apply
      ({ pexp_desc = Pexp_ident { txt = Lident ("case" | "casepar" as name); _ };
         _ }, args) ->
      elab_case wenv env ~loc ~par:(name = "casepar") args
  | Pexp_apply (fn, [ (Nolabel, arg) ]) -> (
      let arg', arg_ctx, arg_ty = elab wenv env arg in
      match fn.pexp_desc with
      | Pexp_ident { txt = Lident name; _ }
        when (not (List.mem_assoc name env))
             && List.mem_assoc name builtin_ops ->
          let op_name, op_ty = List.assoc name builtin_ops in
          let dom, cod =
            match op_ty with TLolli (d, c) -> d, c | _ -> assert false
          in
          if not (sty_equal dom arg_ty) then
            err ~loc:arg.pexp_loc
              "Source: %s expects %s but the argument has type %s"
              name (sty_to_string dom) (sty_to_string arg_ty);
          ( op_apply ~loc
              (src_ident ~loc:fn.pexp_loc ["Op"] op_name)
              arg',
            arg_ctx, cod )
      | Pexp_ident { txt = (Lident name as txt); _ }
        when not (List.mem_assoc name env) ->
          (* host endomorphism rule: a certified ('a,'a) op *)
          ( op_apply ~loc
              (Ab.pexp_ident ~loc:fn.pexp_loc { txt; loc = fn.pexp_loc })
              arg',
            arg_ctx, arg_ty )
      | Pexp_ident { txt = (Ldot _ as txt); _ } ->
          (* qualified host operation, endomorphism rule *)
          ( op_apply ~loc
              (Ab.pexp_ident ~loc:fn.pexp_loc { txt; loc = fn.pexp_loc })
              arg',
            arg_ctx, arg_ty )
      | Pexp_constraint (inner, ct)
        when (match inner.pexp_desc with
              | Pexp_ident { txt = Lident bound; _ } ->
                  not (List.mem_assoc bound env)
              | _ -> true) ->
          (* annotation-directed host operation: the annotation names the
             certified op's domain and codomain in the sealed grammar, so
             non-endomorphisms (distributors, coherences) are typed here,
             before OCaml inference, with located errors *)
          let dom, cod =
            match parse_ty ~wenv ct with
            | TLolli (d, c) -> d, c
            | other ->
                err ~loc:ct.ptyp_loc
                  "Source: a host operation annotation must be a lolli \
                   (dom, cod) lolli, not %s"
                  (sty_to_string other)
          in
          if not (sty_equal dom arg_ty) then
            err ~loc:arg.pexp_loc
              "Source: this host operation expects %s but the argument \
               has type %s"
              (sty_to_string dom) (sty_to_string arg_ty);
          (op_apply ~loc inner arg', arg_ctx, cod)
      | _ ->
          let fn', fn_ctx, fn_ty = elab wenv env fn in
          let dom, cod =
            match fn_ty with
            | TLolli (d, c) -> d, c
            | other ->
                err ~loc:fn.pexp_loc
                  "Source: this expression has type %s and cannot be \
                   applied"
                  (sty_to_string other)
          in
          if not (sty_equal dom arg_ty) then
            err ~loc:arg.pexp_loc
              "Source: this function expects %s but the argument has type \
               %s"
              (sty_to_string dom) (sty_to_string arg_ty);
          let uses, merged = route ~loc fn_ctx arg_ctx in
          ( [%expr [%e src_ident ~loc [] "app"] [%e fn'] [%e arg'] [%e uses]],
            merged, cod ))
  | Pexp_apply (fn, (Nolabel, first) :: rest) ->
      (* curried application: associate to the left *)
      let inner =
        { e with pexp_desc = Pexp_apply (fn, [ (Nolabel, first) ]) }
      in
      elab wenv env { e with pexp_desc = Pexp_apply (inner, rest) }
  | Pexp_match (scrut, arms) -> elab_match wenv env ~loc scrut arms
  | Pexp_construct ({txt = Lident ("Left" | "Right"); _}, _) ->
      err ~loc "Source: Left and Right are available only to reconstruct a sum match"
  | _ ->
      err ~loc
        "Source: unsupported syntax in a source expression (expected a \
         variable, application, pair, let (a,b) = split ..., let%%handle f \
         = u and ... in ..., case ... ~zero:/~one_: or ~left_:/~right_:, or \
         match on a sum or declared datatype)"

and elab_match wenv env ~loc scrut arms =
  let scrut', scrut_ctx, scrut_ty = elab wenv env scrut in
  match scrut_ty with
  | TPlus (a,b) ->
      elab_reconstruct wenv env ~loc scrut' scrut_ctx a b arms
  | TData (mpath, _) ->
      elab_datatype_match wenv env ~loc scrut scrut' scrut_ctx scrut_ty mpath arms
  | other ->
      err ~loc:scrut.pexp_loc
        "Source: match scrutinizes a declared datatype or a binary sum, but the \
         scrutinee has type %s" (sty_to_string other)

and elab_reconstruct wenv env ~loc scrut scrut_ctx a b arms =
  let parse arm =
    let ploc = arm.pc_lhs.ppat_loc in
    (match arm.pc_guard with
     | None -> ()
     | Some g -> err ~loc:g.pexp_loc "Source: sum matches cannot have guards");
    match arm.pc_lhs.ppat_desc with
    | Ppat_construct ({txt = Lident ("Left" | "Right" as side); _},
                      Some ([], {ppat_desc = Ppat_var name; _})) ->
        (match arm.pc_rhs.pexp_desc with
         | Pexp_construct ({txt = Lident tag; _}, Some payload) when side = tag ->
             side, name, payload
         | _ ->
             err ~loc:arm.pc_rhs.pexp_loc
               "Source: the %s arm must reconstruct %s with one payload" side side)
    | _ -> err ~loc:ploc "Source: a sum pattern must be Left x or Right y"
  in
  let arms = List.map parse arms in
  let arm side ty =
    let name, payload =
      match List.filter (fun (s,_,_) -> s = side) arms with
      | [(_,name,payload)] -> name, payload
      | _ -> err ~loc "Source: a sum match needs exactly one %s arm" side
    in
    let v = {stamp = fresh_stamp (); ml_name = name.txt; bty = ty; bloc = name.loc} in
    let body, ctx, result = elab wenv ((name.txt,v)::env) payload in
    let outer = match ctx with
      | x::xs when x.stamp = v.stamp -> xs
      | _ -> err ~loc:name.loc "Source: unused %s payload %s" side name.txt
    in
    let binder = Ab.ppat_var ~loc:name.loc name in
    let record = Ab.pexp_record ~loc
        [({txt = lid_of_path src_mod "run_lam"; loc}, Ab.eabstract ~loc [binder] body)]
        None in
    record, outer, result
  in
  let left, lc, c = arm "Left" a in
  let right, rc, d = arm "Right" b in
  if List.map (fun v -> v.stamp) lc <> List.map (fun v -> v.stamp) rc then
    err ~loc "Source: both sum arms must consume the same nominal linear context; \
              Left uses [%s] but Right uses [%s]" (ctx_names lc) (ctx_names rc);
  let uses, merged = route ~loc scrut_ctx lc in
  ( [%expr [%e src_ident ~loc [] "reconstruct"]
          ~scrutinee:[%e scrut] ~left:[%e left] ~right:[%e right] ~using:[%e uses]],
    merged, TPlus (c,d) )

and elab_datatype_match wenv env ~loc scrut scrut' scrut_ctx scrut_ty mpath arms =
  let mname = Longident.name mpath in
  let ctors =
    match find_datatype mname with
    | Some cs -> cs
    | None ->
        err ~loc:scrut.pexp_loc
          "Source: match requires the [@@source.datatype] declaration of \
           %s in this compilation unit"
          mname
  in
  let parsed =
    List.map
      (fun arm ->
        (match arm.pc_guard with
        | Some g ->
            err ~loc:g.pexp_loc
              "Source: match guards are not part of the Source surface"
        | None -> ());
        match arm.pc_lhs.ppat_desc with
        | Ppat_construct ({ txt = Lident cname; _ }, None) ->
            (cname, arm.pc_lhs.ppat_loc, arm.pc_rhs)
        | Ppat_construct ({ txt = Lident _; _ }, Some _) ->
            err ~loc:arm.pc_lhs.ppat_loc
              "Source: datatype constructors carry no payload in this \
               surface"
        | Ppat_any | Ppat_var _ ->
            err ~loc:arm.pc_lhs.ppat_loc
              "Source: datatype matching is exhaustive by constructor; \
               wildcards are not accepted"
        | _ ->
            err ~loc:arm.pc_lhs.ppat_loc
              "Source: a match arm names one constructor of the \
               scrutinee's datatype")
      arms
  in
  List.iter
    (fun (cname, cloc, _) ->
      if not (List.mem cname ctors) then
        match constructor_owner cname with
        | Some (owner, _) when owner <> mname ->
            err ~loc:cloc
              "Source: constructor %s belongs to datatype %s, not %s"
              cname owner mname
        | _ ->
            err ~loc:cloc
              "Source: %s is not a constructor of datatype %s" cname mname)
    parsed;
  let seen = Hashtbl.create 8 in
  List.iter
    (fun (cname, cloc, _) ->
      if Hashtbl.mem seen cname then
        err ~loc:cloc
          "Source: constructor %s appears twice in this match" cname;
      Hashtbl.add seen cname ())
    parsed;
  (match List.filter (fun c -> not (Hashtbl.mem seen c)) ctors with
  | [] -> ()
  | missing ->
      err ~loc
        "Source: match is not exhaustive; missing constructor%s %s"
        (if List.length missing > 1 then "s" else "")
        (String.concat ", " missing));
  (* elaborate the arms in DECLARATION order — the sole code authority *)
  let elaborated =
    List.map
      (fun cname ->
        let _, _, rhs =
          List.find (fun (c, _, _) -> String.equal c cname) parsed
        in
        elab wenv env rhs)
      ctors
  in
  let _, first_ctx, first_ty = List.hd elaborated in
  List.iteri
    (fun i (_, ctx_i, ty_i) ->
      if not (sty_equal ty_i first_ty) then
        err ~loc
          "Source: the match arms have different types (%s versus %s)"
          (sty_to_string first_ty) (sty_to_string ty_i);
      let same =
        List.length ctx_i = List.length first_ctx
        && List.for_all2 (fun a b -> a.stamp = b.stamp) ctx_i first_ctx
      in
      if not same then
        err ~loc
          "Source: every match arm must consume the same nominal linear \
           context; the %s arm uses [%s] but the %s arm uses [%s]"
          (List.nth ctors 0) (ctx_names first_ctx)
          (List.nth ctors i) (ctx_names ctx_i))
    elaborated;
  if not (first_order wenv first_ty) then
    err ~loc
      "Source: a match result must be first-order data, but the arms \
       have type %s"
      (sty_to_string first_ty);
  let result_wit = p_wit ~loc wenv first_ty in
  let branches_vec =
    vector_of ~loc (List.map (fun (e', _, _) -> e') elaborated)
  in
  let target name =
    Ab.pexp_ident ~loc { txt = Ldot (mpath, name); loc }
  in
  if first_ctx = [] then
    ( [%expr
        [%e target "cases0"]
          ~result:[%e result_wit] ~scrutinee:[%e scrut']
          ~branches:[%e branches_vec]],
      scrut_ctx,
      TTensor (scrut_ty, first_ty) )
  else
    let uses, merged = route ~loc scrut_ctx first_ctx in
    ( [%expr
        [%e target "cases"]
          ~result:[%e result_wit] ~scrutinee:[%e scrut']
          ~branches:[%e branches_vec] ~using:[%e uses]],
      merged,
      TTensor (scrut_ty, first_ty) )

and elab_split wenv env ~loc lp rp producer_call body =
  let producer =
    match producer_call.pexp_desc with
    | Pexp_apply
        ( { pexp_desc =
              Pexp_ident
                { txt = Lident ("split" | "let_tensor" | "let_pair"); _ };
            _ },
          [ (Nolabel, producer) ] ) ->
        producer
    | _ ->
        err ~loc:producer_call.pexp_loc
          "Source: tensor elimination is written let (a, b) = split \
           producer in ..."
  in
  (* a nested tuple component is projected by a further split on a fresh
     binder: let (a, (b, c)) = split e in B  becomes
             let (a, t) = split e in let (b, c) = split t in B *)
  let nest p body =
    match p.ppat_desc with
    | Ppat_tuple [ _; _ ] ->
        let name = Printf.sprintf "__source_split_%d" (fresh_stamp ()) in
        let ploc = p.ppat_loc in
        let inner =
          Ab.pexp_let ~loc:ploc Nonrecursive
            [ Ab.value_binding ~loc:ploc ~pat:p
                ~expr:
                  (Ab.pexp_apply ~loc:ploc
                     (Ab.pexp_ident ~loc:ploc { txt = Lident "split"; loc = ploc })
                     [ (Nolabel, Ab.evar ~loc:ploc name) ]) ]
            body
        in
        (Ab.ppat_var ~loc:ploc { txt = name; loc = ploc }, inner)
    | Ppat_tuple _ ->
        err ~loc:p.ppat_loc "Source: tensors are binary; nest pairs explicitly"
    | _ -> (p, body)
  in
  let rp, body = nest rp body in
  let lp, body = nest lp body in
  let binder_name p =
    match p.ppat_desc with
    | Ppat_var { txt; _ } -> txt
    | _ ->
        err ~loc:p.ppat_loc
          "Source: split binders are variables or nested (a, b) patterns"
  in
  let lname = binder_name lp and rname = binder_name rp in
  let producer', p_ctx, p_ty = elab wenv env producer in
  let lty, rty =
    match p_ty with
    | TTensor (a, b) -> a, b
    | other ->
        err ~loc:producer.pexp_loc
          "Source: split expects a tensor, but this expression has type %s"
          (sty_to_string other)
  in
  (* the sealed API requires body context = left :: right :: outer, so the
     left binder is stamped above the right one *)
  let rb = { stamp = fresh_stamp (); ml_name = rname; bty = rty;
             bloc = rp.ppat_loc } in
  let lb = { stamp = fresh_stamp (); ml_name = lname; bty = lty;
             bloc = lp.ppat_loc } in
  let env' = (lname, lb) :: (rname, rb) :: env in
  let body', body_ctx, body_ty = elab wenv env' body in
  let outer =
    match body_ctx with
    | b1 :: b2 :: rest when b1.stamp = lb.stamp && b2.stamp = rb.stamp ->
        rest
    | _ ->
        let missing =
          List.filter
            (fun b -> not (List.exists (fun c -> c.stamp = b.stamp) body_ctx))
            [ lb; rb ]
        in
        (match missing with
        | b :: _ ->
            err ~loc:b.bloc
              "Source: %s is bound here but never used; both tensor \
               components must be consumed exactly once"
              b.ml_name
        | [] ->
            err ~loc "Source: internal context-ordering error at split")
  in
  let uses, merged = route ~loc p_ctx outer in
  let lpat = Ab.pvar ~loc:lp.ppat_loc lname in
  let rpat = Ab.pvar ~loc:rp.ppat_loc rname in
  let record =
    Ab.pexp_record ~loc
      [ ( { txt = lid_of_path src_mod "run_split"; loc },
          Ab.eabstract ~loc [ lpat; rpat ] body' ) ]
      None
  in
  ( [%expr
      [%e src_ident ~loc [] "let_tensor"]
        ~left_name:[%e Ab.estring ~loc lname]
        ~right_name:[%e Ab.estring ~loc rname]
        [%e s_wit ~loc wenv lty] [%e s_wit ~loc wenv rty]
        [%e producer'] [%e record] [%e uses]],
    merged, body_ty )

(* every leaf of a (possibly nested) split pattern is a distinct variable *)
and check_pattern_leaves pat =
  let seen = Hashtbl.create 8 in
  let rec leaves p =
    match p.ppat_desc with
    | Ppat_var { txt; _ } ->
        if Hashtbl.mem seen txt then
          err ~loc:p.ppat_loc
            "Source: %s is bound twice in this pattern; the components of a \
             tensor are distinct linear variables"
            txt;
        Hashtbl.add seen txt ()
    | Ppat_tuple [ a; b ] -> leaves a; leaves b
    | Ppat_tuple _ ->
        err ~loc:p.ppat_loc "Source: tensors are binary; nest pairs explicitly"
    | _ ->
        err ~loc:p.ppat_loc
          "Source: split binders are variables or nested (a, b) patterns"
  in
  leaves pat

(* let%handle f = u and g = v in body

   Right-hand sides are elaborated in the ORIGINAL environment (a provider
   may be an outer variable of the same name); the body sees the fresh
   stripped interfaces F_i = A_i ⊸ B_i.  The group lowers to one sealed
   [Family.run] over the left-associated [Family.both]/[Family.port]
   descriptor, applied to the pair of the provider bundle and the body as a
   lambda over the left-associated interface tensor, projected by nested
   sealed splits (the backend's one association).  The result is
   C ⊗ Ktree with the extras in binding order. *)
and elab_handle wenv env ~loc ~ext_loc payload =
  let malformed () =
    err ~loc:ext_loc
      "Source: let%%handle binds one or more interfaces to providers: \
       let%%handle f = u and g = v in body"
  in
  let bindings, body =
    match payload with
    | PStr
        [ { pstr_desc =
              Pstr_eval ({ pexp_desc = Pexp_let (rec_flag, vbs, body); _ }, _);
            _ } ] ->
        (match rec_flag with
         | Recursive ->
             err ~loc:ext_loc "Source: let%%handle is not recursive"
         | Nonrecursive -> ());
        (vbs, body)
    | _ -> malformed ()
  in
  if bindings = [] then malformed ();
  (* binders: distinct bare variables *)
  let seen = Hashtbl.create 8 in
  let named =
    List.map
      (fun vb ->
        match vb.pvb_pat.ppat_desc with
        | Ppat_var { txt = name; _ } ->
            if Hashtbl.mem seen name then
              err ~loc:vb.pvb_pat.ppat_loc
                "Source: interface %s is bound twice in one handle group; \
                 the interfaces of a group are distinct"
                name;
            Hashtbl.add seen name ();
            (name, vb.pvb_pat.ppat_loc, vb.pvb_expr)
        | _ ->
            err ~loc:vb.pvb_pat.ppat_loc
              "Source: a handle binder is a bare variable name")
      bindings
  in
  (* providers, in the original environment: u_i : A_i ⊸ (B_i ⊗ K_i) with
     ground A_i *)
  let providers =
    List.map
      (fun (name, _, rhs) ->
        let rhs', rhs_ctx, rhs_ty = elab wenv env rhs in
        let a, b, k =
          match rhs_ty with
          | TLolli (a, TTensor (b, k)) -> (a, b, k)
          | other ->
              err ~loc:rhs.pexp_loc
                "Source: a provider has type (A, (B, K) tensor) lolli, but \
                 the provider of %s has type %s"
                name (sty_to_string other)
        in
        let ga =
          g_wit ~loc:rhs.pexp_loc
            ~what:(Printf.sprintf "the argument type of interface %s" name)
            wenv a
        in
        (rhs', rhs_ctx, a, b, k, ga))
      named
  in
  let n = List.length providers in
  (* the provider bundle and the descriptor, by the same left fold *)
  let bundle, bundle_ctx =
    List.fold_left
      (fun (acc, acc_ctx) (rhs', rhs_ctx, _, _, _, _) ->
        let uses, merged = route ~loc acc_ctx rhs_ctx in
        ( [%expr [%e src_ident ~loc [] "pair"] [%e acc] [%e rhs'] [%e uses]],
          merged ))
      (let rhs', rhs_ctx, _, _, _, _ = List.hd providers in (rhs', rhs_ctx))
      (List.tl providers)
  in
  let descriptor =
    List.fold_left
      (fun acc (_, _, _, b, k, ga) ->
        let port =
          [%expr
            [%e src_ident ~loc ["Family"] "port"] [%e ga]
              [%e s_wit ~loc wenv b] [%e s_wit ~loc wenv k]]
        in
        match acc with
        | None -> Some port
        | Some left ->
            Some [%expr [%e src_ident ~loc ["Family"] "both"] [%e left] [%e port]])
      None providers
    |> Option.get
  in
  (* the interfaces: F_i = A_i ⊸ B_i, stamped so that the body's context
     reads f_1, ..., f_n and the projecting splits are well-ordered:
     f_n, then the comb holding f_1..f_{n-1}, then f_{n-1}, ...; f_1 last *)
  let iface_tys =
    List.map (fun (_, _, a, b, _, _) -> TLolli (a, b)) providers
  in
  let comb tys =
    List.fold_left (fun acc t -> TTensor (acc, t)) (List.hd tys) (List.tl tys)
  in
  let ifaces = Array.make n None in
  let combs = Array.make (n + 1) None in
  let fs_name = Printf.sprintf "__handle_fs_%d" (fresh_stamp ()) in
  let fs_binder =
    { stamp = fresh_stamp (); ml_name = fs_name; bty = comb iface_tys;
      bloc = loc }
  in
  for i = n downto 1 do
    let name, bloc, _ = List.nth named (i - 1) in
    ifaces.(i - 1) <-
      Some { stamp = fresh_stamp (); ml_name = name;
             bty = List.nth iface_tys (i - 1); bloc };
    if i >= 3 then
      combs.(i) <-
        Some { stamp = fresh_stamp ();
               ml_name = Printf.sprintf "__handle_left_%d" (fresh_stamp ());
               bty = comb (List.filteri (fun j _ -> j < i - 1) iface_tys);
               bloc = loc }
  done;
  let iface i = Option.get ifaces.(i - 1) in
  let env' =
    List.fold_left (fun acc i -> (( iface i).ml_name, iface i) :: acc) env
      (List.init n (fun i -> n - i))
  in
  let body', body_ctx, body_ty = elab wenv env' body in
  (* every interface consumed, exactly once (linearity of the rest is the
     body's own) *)
  List.iter
    (fun i ->
      let b = iface i in
      if not (List.exists (fun c -> c.stamp = b.stamp) body_ctx) then
        err ~loc:b.bloc
          "Source: handled interface %s is never used in the body; a linear \
           interface is consumed exactly once"
          b.ml_name)
    (List.init n (fun i -> i + 1));
  (* body_ctx reads f_1 (highest stamp), ..., f_n, then the outer context *)
  let rec prefix k ctx =
    if k > n then ctx
    else
      match ctx with
      | b :: rest when b.stamp = (iface k).stamp -> prefix (k + 1) rest
      | _ -> err ~loc "Source: internal context-ordering error at let%%handle"
  in
  ignore (prefix 1 body_ctx);
  let gc =
    g_wit ~loc:body.pexp_loc ~what:"the result of a handle body" wenv body_ty
  in
  (* the client: λfs. let (comb_{n-1}, f_n) = split fs in ... body, where
     comb_i holds f_1..f_i (combs.(i+1); fs itself for i = n, f_1 for i = 1) *)
  let split_call lb rb src inner =
    let lpat = Ab.pvar ~loc:lb.bloc lb.ml_name in
    let rpat = Ab.pvar ~loc:rb.bloc rb.ml_name in
    let record =
      Ab.pexp_record ~loc
        [ ( { txt = lid_of_path src_mod "run_split"; loc },
            Ab.eabstract ~loc [ lpat; rpat ] inner ) ]
        None
    in
    [%expr
      [%e src_ident ~loc [] "let_tensor"]
        ~left_name:[%e Ab.estring ~loc lb.ml_name]
        ~right_name:[%e Ab.estring ~loc rb.ml_name]
        [%e s_wit ~loc wenv lb.bty] [%e s_wit ~loc wenv rb.bty]
        [%e [%expr [%e src_ident ~loc [] "use"] [%e Ab.evar ~loc src.ml_name]]]
        [%e record]]
  in
  let rec splits i inner inner_ctx =
    (* [inner] consumes f_1..f_i and the outer context; wrap it in the
       split projecting them from comb_i, innermost (i = 2) first *)
    if i > n then (inner, inner_ctx)
    else begin
      let src = if i = n then fs_binder else Option.get combs.(i + 1) in
      let lb = if i = 2 then iface 1 else Option.get combs.(i) in
      let rb = iface i in
      let rest =
        match inner_ctx with
        | b1 :: b2 :: rest when b1.stamp = lb.stamp && b2.stamp = rb.stamp ->
            rest
        | _ -> err ~loc "Source: internal context-ordering error at let%%handle"
      in
      let uses, merged = route ~loc [ src ] rest in
      splits (i + 1) [%expr [%e split_call lb rb src inner] [%e uses]] merged
    end
  in
  let lam_body, lam_body_ctx =
    if n = 1 then (body', body_ctx) else splits 2 body' body_ctx
  in
  let fs_pat =
    if n = 1 then Ab.pvar ~loc:(iface 1).bloc (iface 1).ml_name
    else Ab.pvar ~loc fs_name
  in
  (match lam_body_ctx with
   | b :: _ when n = 1 && b.stamp = (iface 1).stamp -> ()
   | b :: _ when n > 1 && b.stamp = fs_binder.stamp -> ()
   | _ -> err ~loc "Source: internal context-ordering error at let%%handle");
  let client_ctx = List.tl lam_body_ctx in
  let client =
    let record =
      Ab.pexp_record ~loc
        [ ( { txt = lid_of_path src_mod "run_lam"; loc },
            Ab.eabstract ~loc [ fs_pat ] lam_body ) ]
        None
    in
    [%expr
      [%e src_ident ~loc [] "lam"]
        ~name:[%e Ab.estring ~loc (if n = 1 then (iface 1).ml_name else fs_name)]
        [%e s_wit ~loc wenv (comb iface_tys)] [%e s_wit ~loc wenv body_ty]
        [%e record]]
  in
  let uses, merged = route ~loc bundle_ctx client_ctx in
  let ktree = comb (List.map (fun (_, _, _, _, k, _) -> k) providers) in
  ( [%expr
      [%e src_ident ~loc ["Op"] "apply"]
        ([%e src_ident ~loc ["Family"] "run"] [%e descriptor] ~result:[%e gc])
        ([%e src_ident ~loc [] "pair"] [%e bundle] [%e client] [%e uses])],
    merged,
    TTensor (body_ty, ktree) )

and elab_case wenv env ~loc ~par args =
  let name = if par then "casepar" else "case" in
  let result_witness = if par then s_wit else p_wit in
  let result_type scrutinee result =
    if par then TLolli (TLolli (scrutinee, TOne), result)
    else TTensor (scrutinee, result)
  in
  let scrutinee = ref None and zero = ref None and one_ = ref None in
  let left_ = ref None and right_ = ref None in
  List.iter
    (fun (label, value) ->
      match label with
      | Nolabel when !scrutinee = None -> scrutinee := Some value
      | Labelled "zero" when !zero = None -> zero := Some value
      | Labelled "one_" when !one_ = None -> one_ := Some value
      | Labelled "left_" when !left_ = None -> left_ := Some value
      | Labelled "right_" when !right_ = None -> right_ := Some value
      | _ ->
          err ~loc:value.pexp_loc
            "Source: %s takes one scrutinee and either ~zero:/~one_: \
             (qbool) or ~left_:/~right_: (sum) branches" name)
    args;
  let need what = function
    | Some v -> v
    | None -> err ~loc "Source: %s is missing its %s" name what
  in
  let scrutinee = need "scrutinee" !scrutinee in
  (* Both forms require identical types and the same nominal linear
     context. Only the tensor-returning case needs a first-order result. *)
  let elab_branches ~first_name ~second_name first second =
    let first', f_ctx, f_ty = elab wenv env first in
    let second', s_ctx, s_ty = elab wenv env second in
    if not (sty_equal f_ty s_ty) then
      err ~loc
        "Source: the two branches have different types (%s versus %s)"
        (sty_to_string f_ty) (sty_to_string s_ty);
    if not par && not (first_order wenv f_ty) then
      err ~loc
        "Source: a case result must be first-order data, but the branches \
         have type %s"
        (sty_to_string f_ty);
    let same_ctx =
      List.length f_ctx = List.length s_ctx
      && List.for_all2 (fun a b -> a.stamp = b.stamp) f_ctx s_ctx
    in
    if not same_ctx then
      err ~loc
        "Source: both case branches must consume the same nominal linear \
         context; %s uses [%s] but %s uses [%s]"
        first_name (ctx_names f_ctx) second_name (ctx_names s_ctx);
    first', second', f_ctx, f_ty
  in
  match !zero, !one_, !left_, !right_ with
  | None, None, None, None ->
      err ~loc "Source: %s is missing its branches" name
  | (Some _ | None), (Some _ | None), None, None ->
      let zero = need "~zero: branch" !zero in
      let one_ = need "~one_: branch" !one_ in
      let scrut', scrut_ctx, scrut_ty = elab wenv env scrutinee in
      (match scrut_ty with
      | TQBool -> ()
      | other ->
          err ~loc:scrutinee.pexp_loc
            "Source: this case form scrutinizes qbool, but the scrutinee \
             has type %s"
            (sty_to_string other));
      let zero', one', z_ctx, z_ty =
        elab_branches ~first_name:"~zero:" ~second_name:"~one_:" zero one_
      in
      let result_wit = result_witness ~loc wenv z_ty in
      if z_ctx = [] then
        ( [%expr
            [%e src_ident ~loc [] (name ^ "_bool0")]
              ~result:[%e result_wit] ~scrutinee:[%e scrut']
              ~zero:[%e zero'] ~one_:[%e one']],
          scrut_ctx,
          result_type TQBool z_ty )
      else
        let uses, merged = route ~loc scrut_ctx z_ctx in
        ( [%expr
            [%e src_ident ~loc [] (name ^ "_bool")]
              ~result:[%e result_wit] ~scrutinee:[%e scrut']
              ~zero:[%e zero'] ~one_:[%e one'] ~using:[%e uses]],
          merged,
          result_type TQBool z_ty )
  | None, None, (Some _ | None), (Some _ | None) ->
      (* E1: general first-order sum case, targeting the sealed
         tag-preserving [case]/[case0] *)
      let lbr = need "~left_: branch" !left_ in
      let rbr = need "~right_: branch" !right_ in
      let scrut', scrut_ctx, scrut_ty = elab wenv env scrutinee in
      let lt, rt =
        match scrut_ty with
        | TPlus (a, b) -> a, b
        | other ->
            err ~loc:scrutinee.pexp_loc
              "Source: this case form scrutinizes a first-order sum, but \
               the scrutinee has type %s"
              (sty_to_string other)
      in
      let left', right', b_ctx, b_ty =
        elab_branches ~first_name:"~left_:" ~second_name:"~right_:" lbr rbr
      in
      (match not_first_order_reason wenv scrut_ty with
       | None -> ()
       | Some reason ->
           err ~loc:scrutinee.pexp_loc
             "Source: %s requires a first-order scrutinee; %s %s" name
             (sty_to_string scrut_ty) reason);
      let left_wit = p_wit ~loc wenv lt in
      let right_wit = p_wit ~loc wenv rt in
      let result_wit = result_witness ~loc wenv b_ty in
      if b_ctx = [] then
        ( [%expr
            [%e src_ident ~loc [] (name ^ "0")]
              ~left:[%e left_wit] ~right:[%e right_wit]
              ~result:[%e result_wit] ~scrutinee:[%e scrut']
              ~left_branch:[%e left'] ~right_branch:[%e right']],
          scrut_ctx,
          result_type (TPlus (lt, rt)) b_ty )
      else
        let uses, merged = route ~loc scrut_ctx b_ctx in
        ( [%expr
            [%e src_ident ~loc [] name]
              ~left:[%e left_wit] ~right:[%e right_wit]
              ~result:[%e result_wit] ~scrutinee:[%e scrut']
              ~left_branch:[%e left'] ~right_branch:[%e right']
              ~using:[%e uses]],
          merged,
          result_type (TPlus (lt, rt)) b_ty )
  | _ ->
      err ~loc
        "Source: %s mixes ~zero:/~one_: with ~left_:/~right_: branches" name

(* ------------------------------------------------------------------ *)
(* let%source binding assembly                                          *)
(* ------------------------------------------------------------------ *)

type param =
  | Witness of string * string * wkind * Location.t
      (* ml name, type variable, kind *)
  | Src of string * core_type * Location.t
      (* parsed once the witness environment is known *)

(* P.t, S.t and Ground.t in the supported qualification styles *)
let witness_kind_of_path txt =
  let kind = function
    | "P" -> Some WP
    | "S" -> Some WS
    | "Ground" -> Some WGround
    | _ -> None
  in
  match txt with
  | Ldot (Lident m, "t")
  | Ldot (Ldot (Lident "Source", m), "t")
  | Ldot (Ldot (Ldot (Lident "Qpl_surface", "Source"), m), "t") -> kind m
  | _ -> None

let parse_param pat =
  let loc = pat.ppat_loc in
  match pat.ppat_desc with
  | Ppat_constraint ({ ppat_desc = Ppat_var { txt = name; _ }; _ }, ct) -> (
      match ct.ptyp_desc with
      | Ptyp_constr ({ txt; _ }, [ { ptyp_desc = Ptyp_var v; _ } ])
        when witness_kind_of_path txt <> None ->
          Witness (name, v, Option.get (witness_kind_of_path txt), loc)
      | _ -> Src (name, ct, loc))
  | Ppat_var _ ->
      err ~loc
        "Source: every parameter needs a sealed-type annotation, for \
         example (p : (qbool, q) tensor) or a witness (a : 'a P.t), (a : 'a \
         S.t) or (a : 'a Ground.t)"
  | _ -> err ~loc "Source: unsupported parameter pattern"

let collect_params e =
  match e.pexp_desc with
  | Pexp_function (params, constr, Pfunction_body body) ->
      let parsed =
        List.map
          (fun p ->
            match p.pparam_desc with
            | Pparam_val (Nolabel, None, pat) -> parse_param pat
            | Pparam_val _ ->
                err ~loc:p.pparam_loc
                  "Source: parameters are plain annotated patterns without \
                   labels or defaults"
            | Pparam_newtype _ ->
                err ~loc:p.pparam_loc
                  "Source: newtype parameters are not part of the Source \
                   surface; use a witness parameter (a : 'a P.t)")
          params
      in
      let annotation =
        match constr with
        | Some (Pconstraint ct) -> Some ct
        | Some (Pcoerce _) ->
            err ~loc:e.pexp_loc "Source: coercions are not Source syntax"
        | None -> None
      in
      parsed, annotation, body
  | Pexp_function (_, _, Pfunction_cases (_, loc, _)) ->
      err ~loc "Source: function-case syntax is not Source syntax"
  | _ -> [], None, e

let expand_source_binding ~loc (vb : value_binding) : structure_item =
  let name =
    match vb.pvb_pat.ppat_desc with
    | Ppat_var { txt; _ } -> txt
    | _ ->
        err ~loc:vb.pvb_pat.ppat_loc
          "Source: let%%source binds one value name"
  in
  let params, header_annotation, inner = collect_params vb.pvb_expr in
  (* witnesses lead; Source parameters follow *)
  let rec split_params seen_src = function
    | [] -> [], []
    | Witness (n, v, k, l) :: rest ->
        if seen_src then
          err ~loc:l
            "Source: witness parameters must precede the Source parameters";
        let ws, ss = split_params seen_src rest in
        (n, v, k, l) :: ws, ss
    | Src (n, ct, l) :: rest ->
        let ws, ss = split_params true rest in
        ws, (n, ct, l) :: ss
  in
  let witnesses, raw_sources = split_params false params in
  List.iter
    (fun (n, v, k, l) ->
      List.iter
        (fun (n', v', k', _) ->
          if (not (String.equal n n')) && String.equal v v' && k <> k' then
            err ~loc:l
              "Source: type variable '%s has conflicting evidence (%s : '%s \
               %s and %s : '%s %s); introduce it once"
              v n v (kind_name k) n' v' (kind_name k'))
        witnesses)
    witnesses;
  let wenv = List.map (fun (n, v, k, _) -> v, (n, k)) witnesses in
  (* First-order checks belong at control sites, after parsing the type. *)
  let sources = List.map (fun (n, ct, l) -> n, parse_ty ~wenv ct, l) raw_sources in
  let body, result_annotation =
    match inner.pexp_desc with
    | Pexp_constraint (b, ct) -> b, Some (parse_ty ~wenv ct)
    | _ -> inner, Option.map (parse_ty ~wenv) header_annotation
  in
  (* stamp parameters so the outermost lambda binder is outermost in the
     context order: inner binders receive higher stamps *)
  let stamped =
    List.map
      (fun (n, t, l) ->
        n, { stamp = fresh_stamp (); ml_name = n; bty = t; bloc = l })
      sources
  in
  let env = List.rev stamped in
  let body', body_ctx, body_ty = elab wenv env body in
  (match result_annotation with
  | Some annotated when not (sty_equal annotated body_ty) ->
      err ~loc
        "Source: the body has type %s but the binding is annotated %s"
        (sty_to_string body_ty) (sty_to_string annotated)
  | _ -> ());
  (* wrap the Source parameters in sealed lambdas, innermost first *)
  let wrapped, _final_ctx, _final_ty =
    List.fold_left
      (fun (acc_body, acc_ctx, acc_ty) (n, b) ->
        match acc_ctx with
        | head :: rest when head.stamp = b.stamp ->
            let pat = Ab.pvar ~loc:b.bloc n in
            let record =
              Ab.pexp_record ~loc
                [ ( { txt = lid_of_path src_mod "run_lam"; loc },
                    Ab.eabstract ~loc [ pat ] acc_body ) ]
                None
            in
            ( [%expr
                [%e src_ident ~loc [] "lam"]
                  ~name:[%e Ab.estring ~loc n]
                  [%e s_wit ~loc wenv b.bty]
                  [%e s_wit ~loc wenv acc_ty] [%e record]],
              rest,
              TLolli (b.bty, acc_ty) )
        | _ ->
            err ~loc:b.bloc
              "Source: parameter %s is never used; a linear parameter is \
               consumed exactly once"
              n)
      (body', body_ctx, body_ty)
      (List.rev stamped)
  in
  (match _final_ctx with
  | [] -> ()
  | b :: _ ->
      err ~loc:b.bloc "Source: internal error, %s escaped its scope"
        b.ml_name);
  let witness_pats =
    List.map
      (fun (n, v, k, l) ->
        let m = match k with WP -> "P" | WS -> "S" | WGround -> "Ground" in
        Ab.ppat_constraint ~loc:l (Ab.pvar ~loc:l n)
          (Ab.ptyp_constr ~loc:l
             { txt = Ldot (Ldot (Ldot (Lident "Qpl_surface", "Source"),
                                 m), "t");
               loc = l }
             [ Ab.ptyp_var ~loc:l v ]))
      witnesses
  in
  let with_witnesses =
    match witness_pats with
    | [] -> wrapped
    | pats -> Ab.eabstract ~loc pats wrapped
  in
  Ab.pstr_value ~loc Nonrecursive
    [ Ab.value_binding ~loc ~pat:(Ab.pvar ~loc name) ~expr:with_witnesses ]

(* ------------------------------------------------------------------ *)
(* [@@source.datatype]                                                  *)
(* ------------------------------------------------------------------ *)

let has_datatype_attr (td : type_declaration) =
  List.exists
    (fun a -> String.equal a.attr_name.txt "source.datatype")
    td.ptype_attributes

let expand_datatype ~loc (td : type_declaration) : structure_item list =
  let name = td.ptype_name.txt in
  let constructors =
    match td.ptype_kind with
    | Ptype_variant cds when cds <> [] ->
        List.map
          (fun cd ->
            (match cd.pcd_args with
            | Pcstr_tuple [] -> ()
            | _ ->
                err ~loc:cd.pcd_loc
                  "Source: datatype constructors carry no arguments");
            cd.pcd_name.txt)
          cds
    | _ ->
        err ~loc
          "Source: [@@source.datatype] annotates a variant type with at \
           least one nullary constructor"
  in
  let module_name = String.capitalize_ascii name in
  declared_datatypes := (module_name, constructors) :: !declared_datatypes;
  let dt path = Ldot (Ldot (Ldot (Lident "Qpl_surface", "Source"),
                            "Datatype"), path) in
  let rec peano n =
    if n = 0 then Ab.ptyp_constr ~loc { txt = dt "zero"; loc } []
    else Ab.ptyp_constr ~loc { txt = dt "succ"; loc } [ peano (n - 1) ]
  in
  let rec vector = function
    | [] -> Ab.pexp_construct ~loc { txt = dt "VNil"; loc } None
    | label :: rest ->
        Ab.pexp_construct ~loc { txt = dt "VCons"; loc }
          (Some
             (Ab.pexp_tuple ~loc [ Ab.estring ~loc label; vector rest ]))
  in
  let spec =
    Ab.pmod_structure ~loc
      [
        Ab.pstr_type ~loc Recursive
          [
            Ab.type_declaration ~loc ~name:{ txt = "tail"; loc }
              ~params:[] ~cstrs:[] ~kind:Ptype_abstract ~private_:Public
              ~manifest:(Some (peano (List.length constructors - 1)));
          ];
        [%stri let name = [%e Ab.estring ~loc name]];
        [%stri let labels = [%e vector constructors]];
      ]
  in
  let make =
    Ab.pmod_apply ~loc
      (Ab.pmod_apply ~loc
         (Ab.pmod_ident ~loc { txt = dt "Make"; loc })
         spec)
      (Ab.pmod_structure ~loc [])
  in
  [
    Ab.pstr_module ~loc
      (Ab.module_binding ~loc
         ~name:{ txt = Some module_name; loc }
         ~expr:make);
    (let alias =
       Ab.type_declaration ~loc ~name:{ txt = name; loc } ~params:[]
         ~cstrs:[] ~kind:Ptype_abstract ~private_:Public
         ~manifest:
           (Some
              (Ab.ptyp_constr ~loc
                 { txt = Ldot (Lident module_name, "t"); loc }
                 []))
     in
     let alias =
       { alias with
         ptype_attributes =
           [ Ab.attribute ~loc ~name:{ txt = "warning"; loc }
               ~payload:(PStr [ Ab.pstr_eval ~loc
                                  (Ab.estring ~loc "-34") [] ]) ] }
     in
     Ab.pstr_type ~loc Recursive [ alias ]);
  ]

(* ------------------------------------------------------------------ *)
(* M.select ~target:_ [op1; ...; opN]  literal-list vectors             *)
(* ------------------------------------------------------------------ *)

let rec as_literal_list e =
  match e.pexp_desc with
  | Pexp_construct ({ txt = Lident "[]"; _ }, None) -> Some []
  | Pexp_construct
      ({ txt = Lident "::"; _ },
       Some { pexp_desc = Pexp_tuple [ head; tail ]; _ }) -> (
      match as_literal_list tail with
      | Some rest -> Some (head :: rest)
      | None -> None)
  | _ -> None

let select_mapper =
  object
    inherit Ast_traverse.map as super

    method! expression e =
      let e = super#expression e in
      match e.pexp_desc with
      | Pexp_apply
          (({ pexp_desc =
                Pexp_ident
                  { txt =
                      Ldot
                        (mpath,
                         (("permute" | "involution_permute") as op_name));
                    _ };
              _ } as fn),
           [ (Nolabel, arg) ])
        when as_literal_list arg <> None -> (
          let loc = e.pexp_loc in
          let entries =
            match as_literal_list arg with
            | Some entries -> entries
            | None -> assert false
          in
          let mname = Longident.name mpath in
          match find_datatype mname with
          | None ->
              err ~loc:fn.pexp_loc
                "Source: %s.%s over constructor names requires the \
                 [@@source.datatype] declaration of %s in this \
                 compilation unit"
                mname op_name mname
          | Some ctors ->
              let n = List.length ctors in
              if List.length entries <> n then
                err ~loc:arg.pexp_loc
                  "Source: %s.%s lists exactly the %d constructors of %s \
                   (one destination per declared constructor), got %d"
                  mname op_name n mname (List.length entries);
              let index_of entry =
                match entry.pexp_desc with
                | Pexp_construct ({ txt = Lident cname; _ }, None) -> (
                    let rec find i = function
                      | [] -> (
                          match constructor_owner cname with
                          | Some (owner, _) when owner <> mname ->
                              err ~loc:entry.pexp_loc
                                "Source: constructor %s belongs to \
                                 datatype %s, not %s"
                                cname owner mname
                          | _ ->
                              err ~loc:entry.pexp_loc
                                "Source: %s is not a constructor of \
                                 datatype %s"
                                cname mname)
                      | c :: rest ->
                          if String.equal c cname then i
                          else find (i + 1) rest
                    in
                    find 0 ctors, cname)
                | _ ->
                    err ~loc:entry.pexp_loc
                      "Source: a permutation entry names a constructor \
                       of %s"
                      mname
              in
              let images = List.map index_of entries in
              let dup = Hashtbl.create 8 in
              List.iteri
                (fun position (_, cname) ->
                  if Hashtbl.mem dup cname then
                    err ~loc:(List.nth entries position).pexp_loc
                      "Source: constructor %s appears twice; a \
                       permutation lists each constructor exactly once"
                      cname;
                  Hashtbl.add dup cname ())
                images;
              let int_vec =
                vector_of ~loc
                  (List.map
                     (fun (i, _) -> Ab.eint ~loc i)
                     images)
              in
              { e with pexp_desc = Pexp_apply (fn, [ (Nolabel, int_vec) ]) })
      | Pexp_apply
          (({ pexp_desc = Pexp_ident { txt = Ldot (_, "select"); _ }; _ } as
            fn),
           args) ->
          let loc = e.pexp_loc in
          let rewritten =
            List.map
              (fun (label, value) ->
                match label, as_literal_list value with
                | Nolabel, Some ops ->
                    let dt path =
                      Ldot (Ldot (Ldot (Lident "Qpl_surface", "Source"),
                                  "Datatype"), path)
                    in
                    let rec vec = function
                      | [] ->
                          Ab.pexp_construct ~loc { txt = dt "VNil"; loc }
                            None
                      | op :: rest ->
                          Ab.pexp_construct ~loc { txt = dt "VCons"; loc }
                            (Some (Ab.pexp_tuple ~loc [ op; vec rest ]))
                    in
                    label, vec ops
                | _ -> label, value)
              args
          in
          { e with pexp_desc = Pexp_apply (fn, rewritten) }
      | _ -> e
  end

(* ------------------------------------------------------------------ *)
(* Driver                                                               *)
(* ------------------------------------------------------------------ *)

let expand_item (item : structure_item) : structure_item list =
  match item.pstr_desc with
  | Pstr_extension
      (({ txt = "source"; _ },
        PStr [ { pstr_desc = Pstr_value (Nonrecursive, [ vb ]); _ } ]),
       _) ->
      [ expand_source_binding ~loc:item.pstr_loc vb ]
  | Pstr_extension (({ txt = "source"; loc }, _), _) ->
      err ~loc "Source: let%%source expects a single nonrecursive binding"
  | Pstr_type (rec_flag, tds)
    when List.exists has_datatype_attr tds -> (
      match tds with
      | [ td ] when has_datatype_attr td ->
          ignore rec_flag;
          expand_datatype ~loc:item.pstr_loc td
      | _ ->
          err ~loc:item.pstr_loc
            "Source: [@@source.datatype] annotates a single type \
             declaration")
  | _ -> [ item ]

let impl (str : structure) : structure =
  declared_datatypes := [];
  let expanded = List.concat_map expand_item str in
  select_mapper#structure expanded

let () = Driver.register_transformation ~impl "qpl_source"
