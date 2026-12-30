;; M stores mean and variance of a random probability. Cross stores
;; E[A], E[C], Cov(A,C) for two terms using the same incoming subtrees.
(= (SOBP.not (M $p $v)) (M (- 1 $p) $v))
(= (SOBP.cross (Cross $a $c $ac) (Cross $b $d $bd))
   (Cross (* $a $b) (* $c $d)
          (+ (* $ac (+ (* $b $d) $bd)) (* (* $a $c) $bd))))
(= (SOBP.times (M $a $v) (M $b $w))
   (let (Cross $m $other $var) (SOBP.cross (Cross $a $a $v) (Cross $b $b $w))
     (M $m $var)))
(= (SOBP.fit (M $p $v))
   (if (and (SOBP.prob $p) (SOBP.prob $v))
     (if (<= $v 0) (Point $p)
       (let $max (* $p (- 1 $p))
         (if (< $v $max)
           (let $k (- (/ $max $v) 1) (Beta (* $p $k) (* (- 1 $p) $k)))
           NumericalFailure)))
     NumericalFailure))

;; Apply the normalization Jacobian to the two correlated components.
;; Retain the two moments directly after verifying a Beta fit is possible.
(= (SOBP.norm (M $a $v) (M $b $w) $c)
   (let $z (+ $a $b)
     (if (<= $z 0) Impossible
       (let* (($p (/ $b $z)) ($q (/ $a $z))
              ($raw (- (+ (* (* $p $p) $v) (* (* $q $q) $w)) (* (* 2 $p) (* $q $c))))
              ($var (/ (/ $raw $z) $z))
              ($m (M $p (max 0 $var))))
         (if (or (< $var -1e-15) (== (SOBP.fit $m) NumericalFailure))
             NumericalFailure $m)))))
(= (SOBP.fuse (M $x $v) (M $y $w))
   (let* (($a (SOBP.not (M $x $v))) ($b (SOBP.not (M $y $w)))
          ((Cross $u $t $c) (SOBP.cross (Cross (- 1 $x) $x (- 0 $v))
                                        (Cross (- 1 $y) $y (- 0 $w)))))
     (SOBP.norm (SOBP.times $a $b) (SOBP.times (M $x $v) (M $y $w)) $c)))
