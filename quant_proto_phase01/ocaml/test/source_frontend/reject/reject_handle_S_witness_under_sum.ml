open Qpl_surface.Source
let%source bad (a : 'a S.t) (input : ('a, q) plus) =
  input
(* General Source evidence cannot be silently treated as first-order evidence. *)
