;; One inward pass on a validated binary polytree. Only the queried posterior
;; is requested. Stop before entering any unsupported or cyclic network.
(= (SOBP.run $net $q $obs)
   (let $status (SOBP.validate $net $q $obs)
     (if (== $status Ok)
       (case (SOBP.collect $net $q $obs) (
          ((M $p $v) (Posterior $q (SOBP.params $net) (SOBP.ids $net $obs) Ok (M $p $v)))
          ($error $error)))
       $status)))

;; Exclude the recipient factor, so no division by a possibly zero message.
(= (SOBP.collect $net $x $obs)
   (let* (($local (filter-atom $net $f (is-member $x (SOBP.scope $f))))
          ($rest (subtraction-atom $net $local))
          ($hard (collapse (let ($y $b $id) (superpose $obs)
                    (if (== $x $y) (M $b 0) (empty)))))
          ($initial (if (== $hard ()) (M 0.5 0) (car-atom $hard))))
     (foldl-atom $local $initial $acc $factor
       (SOBP.combine $acc (SOBP.send $rest $factor $x $obs)))))
(= (SOBP.combine $a $b)
   (case $a (
     ((M $x $v) (case $b (((M $y $w) (SOBP.fuse $a $b)) ($error $error))))
     ($error $error))))

(= (SOBP.send $rest (CPT $child $ps $rows) $to $obs)
   (let* (($others (exclude-item $to (cons-atom $child $ps)))
          ($in (map-atom $others $y ($y (SOBP.collect $rest $y $obs))))
          ($errors (collapse (let ($y $m) (superpose $in)
                     (case $m (((M $p $v) (empty)) ($bad $bad)))))))
     (if (== $errors ())
       (let* (($table (map-atom $rows $row
                (case $row (((Row $id $ids $law) (SOBP.law $law)) ($d (SOBP.law $d))))))
              ($left (collapse (SOBP.terms $ps $child $table $in $to 0 0 ())))
              ($right (collapse (SOBP.terms $ps $child $table $in $to 1 0 ()))))
         (SOBP.norm (SOBP.sum $left) (SOBP.sum $right) (SOBP.cov $left $right)))
       (car-atom $errors))))

;; Enumerate only this table. Each term starts with a row entry, followed
;; by one selected state of each incoming message in a fixed axis order.
(= (SOBP.pick $x $to $b)
   (if (== $x $to) $b (superpose (0 1))))
(= (SOBP.entry $key $i $m)
   (let (M $p $v) (if (== $i 1) $m (SOBP.not $m)) (Entry $key $i $p $v)))
(= (SOBP.add $x $to $i $in $term)
   (if (== $x $to) $term
     (cons-atom (SOBP.entry $x $i (VE.get $x $in)) $term)))
(= (SOBP.terms $ps $child $table $in $to $b $k $term)
   (if (== $ps ())
     (let $i (SOBP.pick $child $to $b)
       (cons-atom (SOBP.entry $k $i (index-atom $table $k))
                  (SOBP.add $child $to $i $in $term)))
     (let* (($x (car-atom $ps)) ($i (SOBP.pick $x $to $b)))
       (SOBP.terms (cdr-atom $ps) $child $table $in $to $b (+ (* 2 $k) $i)
                   (SOBP.add $x $to $i $in $term)))))

;; Different CPT rows are independent. Complementary states of one row
;; or one incoming message have covariance minus the state variance.
(= (SOBP.pair () ()) (Cross 1 1 0))
(= (SOBP.pair (cons (Entry $x $i $a $v) $xs) (cons (Entry $y $j $b $w) $ys))
   (let $c (if (== $x $y) (if (== $i $j) $v (- 0 $v)) 0)
     (SOBP.cross (Cross $a $b $c) (SOBP.pair $xs $ys))))
(= (SOBP.cov $left $right)
   (FG.total (collapse
     (let* (($l (superpose $left)) ($r (superpose $right))
            ((Cross $a $b $c) (SOBP.pair $l $r))) $c))))
(= (SOBP.value (Entry $x $i $a $v)) $a)
(= (SOBP.sum $terms)
   (M (FG.total (map-atom $terms $term
         (foldl-atom $term 1 $acc $e (* $acc (SOBP.value $e)))))
      (SOBP.cov $terms $terms)))

;; Stamped, already revised sources and one-parent implications. A complete
;; multi-parent table has to be supplied explicitly through SOBP.run.
(= (SOBP.sentence $s)
   (case $s (
     ((Sentence ((Implication $a $b) (stv $p $c)) $ids)
       (CPT $b ($a) ((Point 0.02) (Row $b $ids (stv $p $c)))))
     ((Sentence ($a (stv $p $c)) $ids)
       (if (== (get-metatype $a) Symbol)
           (CPT $a () ((Row $a $ids (stv $p $c)))) Unsupported))
     ($other Unsupported))))
(= (SOBP.query $kb $q $obs)
   (let $net (map-atom $kb $s (SOBP.sentence $s))
     (if (is-member Unsupported (list_to_set $net)) Unsupported
       (if (BP.distinct (collapse (let (CPT $x $ps $rows) (superpose $net) $x)))
           (SOBP.run $net $q $obs) Unsupported))))
