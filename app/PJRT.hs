{-# LANGUAGE OverloadedStrings #-}

-- | PJRT plugin discovery and execution helpers.
--
-- This module mirrors HBayesian's strategy: a 'scripts/pjrt_script.sh' downloads
-- the plugin into 'deps/pjrt/', and the Haskell code references that path by
-- default. Users can override with the 'KMEANS_HHLO_PJRT_PLUGIN' environment
-- variable.
module PJRT
  ( getPluginPath
  , withPJRTCPU
  ) where

import           System.Directory    (doesFileExist)
import           System.Environment  (lookupEnv)
import           HHLO.Runtime.PJRT.Plugin (withPJRT)
import           HHLO.Runtime.PJRT.Types  (PJRTApi, PJRTClient)

-- | Return the path to the PJRT CPU plugin.
--
-- Priority:
--   1. @KMEANS_HHLO_PJRT_PLUGIN@ environment variable
--   2. @deps/pjrt/libpjrt_cpu.so@ (downloaded by 'scripts/pjrt_script.sh')
--   3. Runtime error with instructions
getPluginPath :: IO FilePath
getPluginPath = do
    mEnv <- lookupEnv "KMEANS_HHLO_PJRT_PLUGIN"
    case mEnv of
        Just p  -> return p
        Nothing -> do
            let defaultPath = "deps/pjrt/libpjrt_cpu.so"
            exists <- doesFileExist defaultPath
            if exists
                then return defaultPath
                else error $ unlines
                    [ "PJRT CPU plugin not found at: " ++ defaultPath
                    , ""
                    , "To fix this, either:"
                    , "  1. Run the download script:"
                    , "       ./scripts/pjrt_script.sh"
                    , "  2. Set the environment variable to an existing plugin:"
                    , "       export KMEANS_HHLO_PJRT_PLUGIN=/path/to/libpjrt_cpu.so"
                    ]

-- | Bracket-style PJRT initialization using the CPU plugin.
withPJRTCPU :: (PJRTApi -> PJRTClient -> IO a) -> IO a
withPJRTCPU action = do
    path <- getPluginPath
    withPJRT path action
