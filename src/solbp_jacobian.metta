;; Binary normalized state: (M p v) suffices for the full 2x2 covariance.
(= (SOLBP.covariance (M $p $v)) (($v (- 0 $v)) ((- 0 $v) $v)))
(= (SOLBP.checked $p $v)
   (if (SOBP.all ((SOBP.prob $p) (>= $v 0) (<= $v (* $p (- 1 $p)))))
       (M $p $v) InvalidCovariance))
(= (SOLBP.sq $x) (* $x $x))

;; Derivatives of xy / (xy + (1-x)(1-y)) with independent x and y.
(= (SOLBP.fuse (M $x $v) (M $y $w))
   (let* (($a (- 1 $x)) ($b (- 1 $y)) ($z (+ (* $x $y) (* $a $b))))
     (if (<= $z 0) Impossible
       (SOLBP.checked (/ (* $x $y) $z)
         (+ (* $v (SOLBP.sq (/ (/ (* $y $b) $z) $z)))
            (* $w (SOLBP.sq (/ (/ (* $x $a) $z) $z))))))))

;; Differentiate a product directly, including at zero. Each key occurs
;; once per term. CPT row keys are integers, cavity keys are symbols.
(= (SOLBP.product $term)
   (foldl-atom $term 1 $a $e (* $a (SOBP.value $e))))
(= (SOLBP.partial () $key) 0)
(= (SOLBP.partial (cons (Entry $k $b $p $v) $tail) $key)
   (if (== $k $key)
       (* (if (== $b 1) 1 -1) (SOLBP.product $tail))
       (* $p (SOLBP.partial $tail $key))))
(= (SOLBP.derivative $terms $key)
   (FG.total (map-atom $terms $t (SOLBP.partial $t $key))))
(= (SOLBP.sources $terms)
   (list_to_set (collapse (let* (($t (superpose $terms))
       ((Entry $k $b $p $v) (superpose $t))) (if (> $v 0) ($k $v) (empty))))))
;; Quotient rule for state 1. Sum derivatives across assignments before
;; squaring so repeated uses and complements of each input stay coupled.
(= (SOLBP.contribution ($key $v) $left $right $p $z)
   (let $d (- (* (- 1 $p) (SOLBP.derivative $right $key))
              (* $p (SOLBP.derivative $left $key)))
     (* $v (SOLBP.sq (/ $d $z)))))
(= (SOLBP.factor (CPT $child $ps $table) $to $in)
   (let* (($left (collapse (SOBP.terms $ps $child $table $in $to 0 0 ())))
          ($right (collapse (SOBP.terms $ps $child $table $in $to 1 0 ())))
          ($a (FG.total (map-atom $left $t (SOLBP.product $t))))
          ($b (FG.total (map-atom $right $t (SOLBP.product $t))))
          ($z (+ $a $b)))
     (if (<= $z 0) Impossible
       (let* (($p (/ $b $z)) ($keys (SOLBP.sources (append $left $right))))
         (SOLBP.checked $p (FG.total (map-atom $keys $key
           (SOLBP.contribution $key $left $right $p $z))))))))
