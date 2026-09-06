この記事では、単純な2Dのpoint-to-point Iterative Closest Point (ICP)の実装や式の導出について説明します。

point-to-point ICP [1](#References)は、2つの点群間の移動距離と回転を求める手法です。
LiDARを積んだロボットに対してICPすることで、ロボットの姿勢を指定することができるようになります。

## 2つの点群から姿勢を推定する問題

ICPで解きたい問題は、2つの点群間の移動距離と回転の量です。

この図は、点群sourceとそれを(10, 5)分移動し、60度回転したtargetという点群を示しています。

![2つの点群の例](../../contents_resources/202609/diff_point_clouds.png "example points")

ICPは、このsourceとtargetを入力にとり、移動量である(10, 5)と回転量の60度を出力します。


## アルゴリズム
単純には、点群pがqに限りなく同じになるまで回転と平行移動の推論と移動を繰り返します。
複数回繰り返す理由は、点群の対応関係を正確に出すことができないからです。

1回のイテレーションは次のような手順で行います。
Orthogonal Procrustes problem [2](#References)  [3](#References)を解きます。
- 1. 両方の点群の対応関係を求め、対応関係にある点のみ今回のイテレーションの計算に使う
- 2. 両方の点群の重心を求める
- 3. 重心が原点にくるように2つの点群を移動する
- 4. 回転を推定する
- 5. 移動量を推定する
- 6. 最初の点に回転と移動を反映する

最後に移動量と回転量の各総和が、2つの点群の移動量と回転量です。

### 点群の対応関係を求める
片側の点群のある点がもう片方の点群のどの点と対応するか求めます。
これは単純に距離(ユークリッド距離)が一番近いものを対応する点とします。

なお、点$p_{k}$と点$p_{k+1}$のどちらも点$q_l$に対応することは問題ありません。

### 点群の重心を求める

単純に点群の重心は、単に平均座標です。
```math
\bar{p_x} = \frac{1}{N} \sum_{i}^N p_{ix} \qquad
\bar{p_y} = \frac{1}{N} \sum_{i}^N p_{iy}
```

### 回転を推定する
2Dの場合は、[下の数式のセクション](#角度θを出す式の導出)で導出しますが、点の内積和、外積和、atan2で求めます。

```python

def estimate_angle(points, matched, centroid_points , centroid_matched):
    px,py = centroid_points
    qx,qy = centroid_matched

    dot = 0.0
    cross = 0.0
    for p, q in zip(points, matched):
        ax, ay = p[0] - px, p[1] - py
        bx, by = q[0] - qx, q[1] - qy
        dot += ax * bx + ay * by
        cross += ax * by - ay * bx

    return math.atan2(cross, dot)
```

### 移動の推定
求めた回転で点群1つめのフレームの重心を回転させたものと 2つめのフレームの重心の差ベクトルが移動量になります。


## 実装

```python

import math
from typing import Sequence, Tuple

Point = Tuple[float, float]
Pose = Tuple[float, float, float]

def calc_centroid(points):
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))

def estimate_angle(points, matched, centroid_points , centroid_matched):
    px,py = centroid_points
    qx,qy = centroid_matched

    dot = 0.0
    cross = 0.0
    for p, q in zip(points, matched):
        ax, ay = p[0] - px, p[1] - py
        bx, by = q[0] - qx, q[1] - qy
        dot += ax * bx + ay * by
        cross += ax * by - ay * bx

    return math.atan2(cross, dot)

def estimate_transform(points, matched):
    px,py = calc_centroid(points)
    qx,qy = calc_centroid(matched)

    angle = estimate_angle(points, matched, (px,py), (qx,qy))

    # calc translaction
    c, s = math.cos(angle), math.sin(angle)
    tx = qx - (c * px - s * py)
    ty = qy - (s * px + c * py)
    return tx,  ty, angle

def point_to_point_icp(
    source: Sequence[Point],
    target: Sequence[Point],
    max_iterations: int = 50,
    tolerance: float = 1e-6,
) -> Pose:
    points = [(float(x), float(y)) for x, y in source]
    targets = [(float(x), float(y)) for x, y in target]

    total_angle = 0.0
    total_tx = 0.0
    total_ty = 0.0

    for _ in range(max_iterations):
        matched = [
            min(targets, key=lambda q: (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)
            for p in points
        ]

        tx, ty, angle = estimate_transform(points, matched)

        c, s = math.cos(angle), math.sin(angle)
        # new points
        points = [(c * x - s * y + tx, s * x + c * y + ty) for x, y in points]

        # calc sum of the amount of translation
        total_tx, total_ty = (
            c * total_tx - s * total_ty + tx,
            s * total_tx + c * total_ty + ty,
        )
        total_angle = math.atan2(
            math.sin(total_angle + angle), math.cos(total_angle + angle)
        )

        if math.hypot(tx, ty) < tolerance and abs(angle) < tolerance:
            break

    return total_tx, total_ty, total_angle
```

## 推論の途中経過の観察
冒頭の例で示した点群を実際にこのプログラムで推論し、その途中状態を表示してみました。
グレーの点群が移動後の点群で、色つきのものは各イテレーションで推論した移動を反映したもとの点群です。

iter20ほどで推論がほぼ収束してそうです。

![推論の途中経過の観察](../../contents_resources/202609/source_moves.png "point moves")


## 角度θを出す式の導出

それぞれ、原点に重心が来るように移動した点群を$p_i\prime$ , $q_i\prime$とします。

目的関数は次のようになります。
ここで、$R^\top R = I$を使います。
```math
E(R(\theta)) = \sum_i   \|  q_i\prime - R(\theta)p_i\prime \|^2 = \sum_i (   \|  q_i\prime \|^2 + \|  p_i\prime \|^2   - 2 q_i\prime^\top R(\theta) p_i\prime   )
```


$R(\theta)$に関係ない部分を除外すると、次のようなargmin問題になります。

```math
arg min \sum_i - 2q_i\prime^\top R(\theta) p_i\prime
```


 さらにargminを解くのに係数も不要で、符号を逆転しargmaxにします。
```math
arg max \sum_i  q_i\prime^\top R(\theta) p_i\prime
```

2Dの回転は1変数なので、微分で角度θをだすことができます。

SVDでθを出す版も書いておきます。

3Dは回転は3軸のため微分ではなく特異値分解(SVD)等で求める必要があります。


### 微分で角度θを出す



1軸の回転行列は、

```math
R(\theta) = \left(
\begin{matrix} 
cos(\theta) & -sin(\theta)  \\ 
sin(\theta)  & cos(\theta) 
\end{matrix}
\right)
```

$p_i\prime$と$q_i\prime$は、
```math
p_i\prime = \left(
\begin{matrix} 
p_{ix}\prime \\ 
p_{iy}\prime
\end{matrix}
\right)
\qquad
q_i\prime = \left(
\begin{matrix} 
q_{ix}\prime \\ 
q_{iy}\prime
\end{matrix}
\right)

```
とします。


$q_i\prime^\top R(\theta) p_i\prime$を展開すると、

```math
q_i\prime^\top R(\theta) p_i\prime = (q_{ix}\prime p_{ix}\prime +q_{iy}\prime p_{iy}\prime ) cos(\theta) +
(q_{iy}\prime p_{ix}\prime - q_{ix}\prime p_{iy}\prime ) sin(\theta)

```

ここで、全ての点についてまとめ、
```math

A = \sum_i q_{ix}\prime p_{ix}\prime +q_{iy}\prime p_{iy}\prime \qquad  B = \sum_i q_{iy}\prime p_{ix}\prime - q_{ix}\prime p_{iy}\prime 
```
とすると、
```math
argmax \quad  f(\theta) = A cos(\theta) + B sin(\theta)

```
を解く問題となります。

微分すると、
```math
\frac{df}{d\theta} = -Asin(\theta) + Bcos(\theta)

```

なので、
```math
 -Asin(\theta) + Bcos(\theta) = 0
 ```

```math
tan(\theta) = \frac{B}{A}
```
```math
\leftrightarrow
 \theta = atan2(B, A) = atan2(\sum_i q_{iy}\prime p_{ix}\prime - q_{ix}\prime p_{iy}\prime ,  \sum_i q_{ix}\prime p_{ix}\prime +q_{iy}\prime p_{iy}\prime )
```



### (SVD) 角度θを出す



$q_i\prime^\top R(\theta) p_i\prime$はスカラーなので、trしてもおなじです。

```math
\sum_i  tr ( q_i\prime^\top R(\theta) p_i\prime )
```


trの巡回性を使って変形する。
```math
\sum_i  tr ( q_i\prime^\top R(\theta) p_i\prime ) = tr ( R(\theta) \sum_i  p_i\prime q_i\prime^\top )

```

ここで、  $H = \sum_i  p_i\prime q_i\prime^\top$ とすると、 $tr(R(\theta) H)$

さらに、HをSVDし、
```math
H = U \Sigma V^\top
```

さらに、巡回性を利用し
```math
tr ( R(\theta) H) = tr ( R(\theta) U \Sigma V^\top ) = tr(V^\top R(\theta) U \Sigma)
```

$\Sigma$は、対角成分が非負で他が0なので、最大化には$V^\top R(\theta) U$の対角成分以外は0でよい。
また、$V^\top R(\theta) U $は直交行列なので、各要素は1を超えない。

よって、
```math
V^\top R(\theta) U  = I
```
これを変形すると、

```math
R(\theta) = VU^\top
```

これに代入して、$\theta$を出します。

```math
R(\theta) = \left(
\begin{matrix} 
cos(\theta) & -sin(\theta)  \\ 
sin(\theta)  & cos(\theta) 
\end{matrix}
\right)
```


## References
- [1] Besl PJ, McKay ND (1992) A method for registration of 3-D shapes
    -  IEEE Trans Pattern Anal Mach Intell 14:239–256.
    - [https://ieeexplore.ieee.org/document/121791](https://ieeexplore.ieee.org/document/121791)
- [2] Arun, K. Somani, Thomas S. Huang, and Steven D. Blostein (1987) Least-squares fitting of two 3-D point sets
    - IEEE Transactions on pattern analysis and machine intelligence 5 (1987): 698-700.
    - [https://ieeexplore.ieee.org/document/4767965](https://ieeexplore.ieee.org/document/4767965)
- [3] Schönemann, P. H. A generalized solution of the orthogonal procrustes problem.
   - Psychometrika 31, 1–10 (1966).
   - [https://web.stanford.edu/class/cs273/refs/procrustes.pdf](https://web.stanford.edu/class/cs273/refs/procrustes.pdf)
