;; Synchronous factor-to-variable sweeps. Each Link identifies its source
;; by the child of its CPT. Exclude that factor from its own input cavity.
(= (SOLBP.combine $acc $msg)
   (case $acc (((M $p $v) (SOLBP.fuse $acc $msg)) ($error $error))))
(= (SOLBP.cavity $ms $x $omit $obs)
   (let* (($hard (SOLBP.observed $x $obs))
          ($init (if (== $hard ()) (M 0.5 0) (M (car-atom $hard) 0)))
          ($in (collapse (let (Link $id $y $m) (superpose $ms)
                     (if (and (== $y $x) (not (== $id $omit))) $m (empty))))))
     (foldl-atom $in $init $a $m (SOLBP.combine $a $m))))

(= (SOLBP.proposal (CPT $id $ps $rows) $x $ms $obs)
   (let* (($others (exclude-item $x (cons-atom $id $ps)))
          ($in (map-atom $others $y ($y (SOLBP.cavity $ms $y $id $obs))))
          ($errors (collapse (let ($y $m) (superpose $in)
                    (case $m (((M $p $v) (empty)) ($bad $bad)))))))
     (if (== $errors ())
       (SOLBP.factor (CPT $id $ps $rows) $x $in) (car-atom $errors))))

;; Relax both fixed-point coordinates. Residuals always compare with the
;; undamped proposal, never the size of the step taken.
(= (SOLBP.mix $a $b $rate) (+ (* (- 1 $rate) $a) (* $rate $b)))
(= (SOLBP.sweep () $fs $ms $obs $rate $dm $dv $out)
   (Sweep $dm $dv (reverse $out)))
(= (SOLBP.sweep (cons (Link $id $x (M $p $v)) $tail) $fs $ms $obs $rate $dm $dv $out)
   (case (SOLBP.proposal (VE.get $id $fs) $x $ms $obs) (
     ((M $m $w)
       (let $next (M (SOLBP.mix $p $m $rate) (SOLBP.mix $v $w $rate))
         (SOLBP.sweep $tail $fs $ms $obs $rate
           (max $dm (abs-math (- $p $m))) (max $dv (abs-math (- $v $w)))
           (cons-atom (Link $id $x $next) $out))))
     ($bad $bad))))

(= (SOLBP.failure $why $k $dm $dv)
   (if (== $why InvalidCovariance)
       (SOLBP InvalidCovariance $k $dm $dv Supported Invalid ())
       (SOLBP ZeroNormalizer $k $dm $dv Supported Unchecked ())))
(= (SOLBP.finish ($q $params $ids) $obs $ms $k $dm $dv)
   (case (SOLBP.cavity $ms $q () $obs) (
     ((M $p $v) (SOLBP Converged $k $dm $dv Supported Valid
                  (Posterior $q $params $ids Ok (M $p $v))))
     ($bad (SOLBP.failure $bad $k $dm $dv)))))
(= (SOLBP.loop $fs $ms $obs $query $k (Options $limit $mt $vt $rate $trace))
   (case (SOLBP.sweep $ms $fs $ms $obs $rate 0 0 ()) (
     ((Sweep $dm $dv $next)
       (let $log (if $trace (println! (Residual $k $dm $dv)) True)
         (if (and (<= $dm $mt) (<= $dv $vt))
           (SOLBP.finish $query $obs $ms $k $dm $dv)
           (if (>= $k $limit) (SOLBP Limit $k $dm $dv Supported Valid ())
             (SOLBP.loop $fs $next $obs $query (+ $k 1) (Options $limit $mt $vt $rate $trace))))))
     ($bad (SOLBP.failure $bad $k NA NA)))))

(= (SOLBP.start $net $q $obs $opts)
   (let* (($fs (collapse (let* (($f (superpose $net)) ((CPT $x $ps $r) $f))
                           ($x (SOLBP.compile $f)))))
          ($ms (collapse (let* ((($id $f) (superpose $fs)) ($scope (SOBP.scope $f)))
                           (Link $id (superpose $scope) (M 0.5 0)))))
          ($query ($q (SOBP.params $net) (SOBP.ids $net $obs))))
     (SOLBP.loop $fs $ms $obs $query 1 $opts)))
(= (SOLBP.options $n $mt $vt $rate)
   (if (SOBP.all ((SOBP.id $n) (== (get-type $mt) Number)
                  (== (get-type $vt) Number) (SOBP.prob $rate)))
     (SOBP.all ((> $n 0) (>= $mt 0) (>= $vt 0) (> $rate 0))) False))
(= (SOLBP.solve $net $q $obs $n $mt $vt $rate $trace)
   (if (SOLBP.options $n $mt $vt $rate)
     (case (SOLBP.support $net $q $obs) (
       (Supported (SOLBP.start $net $q $obs (Options $n $mt $vt $rate $trace)))
       (Impossible (SOLBP Impossible 0 NA NA Impossible Unchecked ()))
       ($error $error)))
     Invalid))
(= (SOLBP.run $net $q $obs $n $mt $vt $rate)
   (SOLBP.solve $net $q $obs $n $mt $vt $rate False))
(= (SOLBP.trace $net $q $obs $n $mt $vt $rate)
   (SOLBP.solve $net $q $obs $n $mt $vt $rate True))
