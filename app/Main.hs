{-# LANGUAGE DataKinds        #-}
{-# LANGUAGE TypeApplications #-}

module Main (main) where

import Data.Proxy
import GHC.Float (float2Double)
import GHC.TypeLits
import System.Random
import qualified Data.Vector.Storable as V

import HHLO.IR.Pretty (render)
import HHLO.Runtime.Buffer (toDeviceF32, fromDeviceF32)
import HHLO.Runtime.Compile (compileWithOptions, defaultCompileOptions)
import HHLO.Runtime.Execute (execute)

import KMeans
import Plot
import PJRT

-- ---------------------------------------------------------------------------
-- Host-side data generation
-- ---------------------------------------------------------------------------

-- | Box-Muller transform: pairs of uniform [0,1) -> standard normal N(0,1).
boxMuller :: StdGen -> [Float]
boxMuller g = go (randoms g)
  where
    go (u1 : u2 : us) =
        let r     = sqrt (-2.0 * log u1)
            theta = 2.0 * pi * u2
        in r * cos theta : r * sin theta : go us
    go _ = []

generateBlobs :: StdGen -> [Float]
generateBlobs gen =
    let (g1, g2)   = split gen
        (g2a, g2b) = split g2
        c1 = take (1000 * 2) $ boxMuller g1
        c2 = take (1000 * 2) $ map (+ 3.0) $ boxMuller g2a
        c3 = take (1000 * 2) $ map (+ 6.0) $ boxMuller g2b
    in c1 ++ c2 ++ c3

-- ---------------------------------------------------------------------------
-- Host-side label assignment (nearest center)
-- ---------------------------------------------------------------------------

assignLabelsHost :: [Float] -> [Float] -> [Int]
assignLabelsHost points centers =
    [ nearest i | i <- [0, 2 .. length points - 2] ]
  where
    nearest i =
        let px = points !! i
            py = points !! (i + 1)
            dists = [ (px - cx)*(px - cx) + (py - cy)*(py - cy)
                    | j <- [0 .. 2]
                    , let cx = centers !! (j*2)
                    , let cy = centers !! (j*2+1)
                    ]
        in snd $ minimum $ zip dists [0..]

-- ---------------------------------------------------------------------------
-- Main driver
-- ---------------------------------------------------------------------------

main :: IO ()
main = do
    putStrLn "generating blobs"
    let gen         = mkStdGen 42
        points      = generateBlobs gen
        initCenters = take (fromIntegral (k * d)) points

    putStrLn "start kmeans"
    withPJRTCPU $ \api client -> do
        -- Compile
        exec <- compileWithOptions api client (render kmeansModule) defaultCompileOptions

        -- Upload
        dataBuf <- toDeviceF32 api client (V.fromList points)
                          [fromIntegral n, fromIntegral d]
        initBuf <- toDeviceF32 api client (V.fromList initCenters)
                          [fromIntegral k, fromIntegral d]

        -- Execute (single device call — loop runs on-device)
        [centersBuf] <- execute api exec [dataBuf, initBuf]

        -- Download
        centersVec <- fromDeviceF32 api centersBuf (fromIntegral (k * d))
        let centers = V.toList centersVec

        -- Assign labels on host for plotting
        let labels = assignLabelsHost points centers
            xs = [ float2Double (points !! i) | i <- [0, 2 .. length points - 2] ]
            ys = [ float2Double (points !! (i+1)) | i <- [0, 2 .. length points - 2] ]
            cs = map (("c" ++) . show) labels

        plot xs ys cs
        putStrLn "Wrote kmeans.html"
  where
    n = natVal (Proxy @N)
    d = natVal (Proxy @D)
    k = natVal (Proxy @K)
