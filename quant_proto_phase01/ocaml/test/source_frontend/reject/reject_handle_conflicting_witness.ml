(* One type variable, two kinds of evidence: the rewriter cannot tell which
   governs the sites of 'a. *)

open Qpl_surface.Source

let%source bad (a : 'a P.t) (b : 'a S.t) (x : 'a) = x

let _ = bad
