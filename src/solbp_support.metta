;; The underlying undirected graph may have loops, the parent DAG may not.
(= (SOLBP.ready (CPT $x $ps $rows) $done)
   (== (subtraction-atom $ps $done) ()))
(= (SOLBP.order $net $done $out)
   (if (== $net ()) $out
     (let $ready (filter-atom $net $f (SOLBP.ready $f $done))
       (if (== $ready ()) Unsupported
         (let $names (collapse (let (CPT $x $ps $rows) (superpose $ready) $x))
           (SOLBP.order (subtraction-atom $net $ready)
                        (append $done $names) (append $out $ready)))))))
(= (SOLBP.compile (CPT $x $ps $rows))
   (CPT $x $ps (map-atom $rows $row
       (case $row (((Row $id $ids $law) (SOBP.law $law)) ($d (SOBP.law $d)))))))
(= (SOLBP.observed $x $obs)
   (collapse (let ($y $b $id) (superpose $obs) (if (== $x $y) $b (empty)))))
(= (SOLBP.open (M $p $v)) (and (> $p 0) (< $p 1)))
(= (SOLBP.free (CPT $x $ps $rows) $obs)
   (or (== (SOLBP.observed $x $obs) ()) (SOBP.all (map-atom $rows $m (SOLBP.open $m)))))

;; Search for one joint witness without multiplying tiny probabilities.
;; Stop at the first successful branch. Unobserved tables with all parents
;; assigned always have at least one possible state.
(= (SOLBP.witness () $obs $a) True)
(= (SOLBP.witness (cons (CPT $x $ps $rows) $tail) $obs $a)
   (let* (($k (foldl-atom $ps 0 $i $y (+ (* 2 $i) (VE.get $y $a))))
          ((M $p $v) (index-atom $rows $k))
          ($hard (SOLBP.observed $x $obs))
          ($zero (and (< $p 1) (not (== $hard (1)))))
          ($one (and (> $p 0) (not (== $hard (0))))))
     (if (if $zero (SOLBP.witness $tail $obs (cons-atom ($x 0) $a)) False)
         True (if $one (SOLBP.witness $tail $obs (cons-atom ($x 1) $a)) False))))
(= (SOLBP.support $net $q $obs)
   (let $status (SOBP.inspect $net $q $obs False)
     (if (== $status Ok)
       (let $order (SOLBP.order $net () ())
         (if (== $order Unsupported) Unsupported
           (let $fs (map-atom $order $f (SOLBP.compile $f))
             (if (SOBP.all (map-atom $fs $f (SOLBP.free $f $obs))) Supported
               (if (SOLBP.witness $fs $obs ()) Supported Impossible)))))
       $status)))
