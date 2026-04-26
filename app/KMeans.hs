{-# LANGUAGE DataKinds           #-}
{-# LANGUAGE OverloadedStrings   #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications    #-}
{-# LANGUAGE TypeOperators       #-}

module KMeans
  ( kmeansModule
  , type N
  , type K
  , type D
  ) where

import Data.Int (Int64)
import Data.Proxy
import Prelude hiding (compare, sqrt)
import GHC.TypeLits
import HHLO.Core.Types
import HHLO.EDSL.Ops
import HHLO.IR.AST
import HHLO.IR.Builder

-- ---------------------------------------------------------------------------
-- Shape parameters (known at compile time)
-- ---------------------------------------------------------------------------

type N = 3000  -- number of points
type K = 3     -- number of clusters
type D = 2     -- dimensions

-- ---------------------------------------------------------------------------
-- Pairwise squared Euclidean distance via broadcasting
-- ---------------------------------------------------------------------------

pairwiseDistance :: Tensor '[N, D] F32 -> Tensor '[K, D] F32 -> Builder (Tensor '[N, K] F32)
pairwiseDistance dat cent = do
    a <- broadcastWithDims @'[N, D] @'[N, K, D] [0, 2] dat
    b <- broadcastWithDims @'[K, D] @'[N, K, D] [1, 2] cent
    d <- sub a b
    s <- multiply d d
    reduceSumDim @'[N, K, D] @'[N, K] [2] s

-- ---------------------------------------------------------------------------
-- Cluster assignment — hardcoded 3-way argmin using slice + compare + select
--
-- Returns F32 labels (0.0, 1.0, 2.0) so we avoid I64 device-to-host transfer.
-- ---------------------------------------------------------------------------

assignClusters :: Tensor '[N, 3] F32 -> Builder (Tensor '[N] F32)
assignClusters dists = do
    let n = fromIntegral (natVal (Proxy @N)) :: Int64

    -- Slice out each column as [N, 1]
    c0 <- slice @'[N, 3] @'[N, 1] dists [0, 0] [n, 1] [1, 1]
    c1 <- slice @'[N, 3] @'[N, 1] dists [0, 1] [n, 2] [1, 1]
    c2 <- slice @'[N, 3] @'[N, 1] dists [0, 2] [n, 3] [1, 1]

    -- Boolean masks
    m01 <- lessThanOrEqual c0 c1
    m02 <- lessThanOrEqual c0 c2

    falseConst <- constant @'[N, 1] @'Bool 0.0
    trueConst  <- constant @'[N, 1] @'Bool 1.0

    -- is0 = (c0 <= c1) && (c0 <= c2)
    is0 <- select m01 m02 falseConst

    -- is1 = !is0 && (c1 <= c2)
    notIs0 <- select is0 falseConst trueConst
    m12    <- lessThanOrEqual c1 c2
    is1    <- select notIs0 m12 falseConst

    -- is2 = !is0 && !is1
    notIs1 <- select is1 falseConst trueConst
    is2    <- select notIs0 notIs1 falseConst

    -- Convert bool masks to F32 indices
    is0F <- convert @'[N, 1] @'Bool @F32 is0
    is1F <- convert @'[N, 1] @'Bool @F32 is1
    is2F <- convert @'[N, 1] @'Bool @F32 is2

    zero <- constant @'[N, 1] @F32 0.0
    one  <- constant @'[N, 1] @F32 1.0
    two  <- constant @'[N, 1] @F32 2.0

    r0 <- multiply is0F zero
    r1 <- multiply is1F one
    r2 <- multiply is2F two

    r01 <- add r0 r1
    res <- add r01 r2

    reshape @'[N, 1] @'[N] res

-- ---------------------------------------------------------------------------
-- Center update — one-hot mask + matmul (static-shape friendly)
-- ---------------------------------------------------------------------------

updateCenters :: Tensor '[N, D] F32 -> Tensor '[N] F32 -> Builder (Tensor '[K, D] F32)
updateCenters dat labels = do
    -- Broadcast labels [N] -> [N, K]
    labelsBC <- broadcastWithDims @'[N] @'[N, K] [0] labels

    -- Cluster indices [K] = [0, 1, 2] as F32 for comparison
    idxs   <- iota @'[K] 0
    idxsF  <- convert @'[K] @I64 @F32 idxs
    idxsBC <- broadcastWithDims @'[K] @'[N, K] [1] idxsF

    -- One-hot mask [N, K] Bool -> F32
    maskB <- equal labelsBC idxsBC
    maskF <- convert @'[N, K] @'Bool @F32 maskB

    -- Weighted sum: transpose(mask) @ data  => [K, N] @ [N, D] -> [K, D]
    maskT <- transpose @'[N, K] @'[K, N] [1, 0] maskF
    wsum  <- matmul maskT dat

    -- Count points per cluster [K]
    cnt  <- reduceSumDim @'[N, K] @'[K] [0] maskF
    cntB <- broadcastWithDims @'[K] @'[K, D] [0] cnt

    divide wsum cntB

-- ---------------------------------------------------------------------------
-- Single Lloyd step
-- ---------------------------------------------------------------------------

lloydStep :: Tensor '[N, D] F32 -> Tensor '[K, D] F32 -> Builder (Tensor '[K, D] F32)
lloydStep dat centers = do
    dists  <- pairwiseDistance dat centers
    labels <- assignClusters dists
    updateCenters dat labels

-- ---------------------------------------------------------------------------
-- Convergence metric: Frobenius norm of center movement
-- ---------------------------------------------------------------------------

centerDiff :: Tensor '[K, D] F32 -> Tensor '[K, D] F32 -> Builder (Tensor '[] F32)
centerDiff c1 c2 = do
    d  <- sub c1 c2
    d2 <- multiply d d
    s  <- reduceSum d2
    sqrt s

-- ---------------------------------------------------------------------------
-- Lloyd iteration — whileLoop2 with closure over data
-- ---------------------------------------------------------------------------

lloyd :: Tensor '[N, D] F32 -> Tensor '[K, D] F32 -> Builder (Tensor '[K, D] F32)
lloyd dat initCenters = do
    -- A large tensor guaranteed to differ from initCenters on first check
    huge <- constant @'[K, D] @F32 1e10

    Tuple2 final _ <- whileLoop2 initCenters huge
        (\c p -> do
            diff <- centerDiff c p
            tol  <- constant @'[] @F32 1e-4
            compare diff tol "GT")
        (\c _ -> do
            nxt <- lloydStep dat c
            returnTuple2 nxt c)

    return final

-- ---------------------------------------------------------------------------
-- Top-level StableHLO module
--
-- kmeans(data: [N, D], init_centers: [K, D]) -> [K, D]
-- ---------------------------------------------------------------------------

kmeansModule :: Module
kmeansModule = moduleFromBuilder @'[K, D] @F32 "main"
    [ FuncArg "data"        (TensorType [n, d] F32)
    , FuncArg "init_centers"(TensorType [k, d] F32)
    ]
    $ do
        dat   <- arg @'[N, D] @F32
        initC <- arg @'[K, D] @F32
        lloyd dat initC
  where
    n = natVal (Proxy @N)
    d = natVal (Proxy @D)
    k = natVal (Proxy @K)
