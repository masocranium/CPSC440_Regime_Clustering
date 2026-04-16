USE [ML]
GO

IF NOT EXISTS (SELECT * FROM sys.schemas WHERE name = 'RegimeModeling')
BEGIN
    EXEC('CREATE SCHEMA [RegimeModeling]')
END
GO

SET ANSI_NULLS ON
GO
SET QUOTED_IDENTIFIER ON
GO

-- =============================================
-- 1. Feature Management (FeatureSets & Definitions)
-- =============================================
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'FeatureSets' AND schema_id = SCHEMA_ID('RegimeModeling'))
BEGIN
    CREATE TABLE [RegimeModeling].[FeatureSets](
        [FeatureSetID] [int] IDENTITY(1,1) NOT NULL,
        [FeatureSetHash] [nvarchar](64) NOT NULL, -- SHA256 hash for uniqueness
        [CreatedDate] [datetime] DEFAULT (getdate()),
        CONSTRAINT [PK_FeatureSets] PRIMARY KEY CLUSTERED ([FeatureSetID] ASC),
        CONSTRAINT [UQ_FeatureSets_Hash] UNIQUE ([FeatureSetHash])
    );
END
GO

IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'FeatureDefinitions' AND schema_id = SCHEMA_ID('RegimeModeling'))
BEGIN
    CREATE TABLE [RegimeModeling].[FeatureDefinitions](
        [FeatureDefinitionID] [int] IDENTITY(1,1) NOT NULL,
        [FeatureSetID] [int] NOT NULL,
        [FeatureName] [nvarchar](255) NOT NULL,
        [Transformation] [nvarchar](50) NULL, -- e.g., 'LogDiff', 'StandardScalar'
        CONSTRAINT [PK_FeatureDefinitions] PRIMARY KEY CLUSTERED ([FeatureDefinitionID] ASC),
        CONSTRAINT [FK_FeatureDefinitions_FeatureSets] FOREIGN KEY ([FeatureSetID]) REFERENCES [RegimeModeling].[FeatureSets] ([FeatureSetID])
    );
END
GO

-- =============================================
-- 2. Central Runs Table
-- All models (KMeans, HMM, VAE, SC-HMM) link back to this.
-- Dependencies on Projects table have been removed.
-- =============================================
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'Runs' AND schema_id = SCHEMA_ID('RegimeModeling'))
BEGIN
    CREATE TABLE [RegimeModeling].[Runs](
        [RunID] [int] IDENTITY(1,1) NOT NULL,
        [ProjectName] [nvarchar](255) NULL, -- Optional string label for grouping if needed
        [ModelType] [nvarchar](50) NOT NULL, -- 'KMeans', 'GaussianHMM', 'SpectralHMM', 'MixtureVAE'
        [FeatureSetID] [int] NOT NULL,
        [RunDate] [datetime] DEFAULT (getdate()),
        [Hyperparameters] [nvarchar](max) NULL, -- JSON string of config (e.g., {"n_states": 4, "beta": 1.5})
        [TrainingStartDate] [date] NULL,
        [TrainingEndDate] [date] NULL,
        [GitCommitHash] [nvarchar](40) NULL,
        CONSTRAINT [PK_Runs] PRIMARY KEY CLUSTERED ([RunID] ASC),
        CONSTRAINT [FK_Runs_FeatureSets] FOREIGN KEY ([FeatureSetID]) REFERENCES [RegimeModeling].[FeatureSets] ([FeatureSetID])
    );
END
GO

-- =============================================
-- 3. Model-Specific Results Tables
-- =============================================

-- 3.1. K-Means (Baseline)
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'Results_KMeans' AND schema_id = SCHEMA_ID('RegimeModeling'))
BEGIN
    CREATE TABLE [RegimeModeling].[Results_KMeans](
        [RunID] [int] NOT NULL,
        [Inertia] [float] NULL,
        [SilhouetteScore] [float] NULL,
        [Centroids] [nvarchar](max) NULL, -- JSON: Location of cluster centers
        [Converged] [bit] NULL,
        [N_Iter] [int] NULL,
        CONSTRAINT [PK_Results_KMeans] PRIMARY KEY CLUSTERED ([RunID] ASC),
        CONSTRAINT [FK_Results_KMeans_Runs] FOREIGN KEY ([RunID]) REFERENCES [RegimeModeling].[Runs] ([RunID])
    );
END
GO

-- 3.2. Gaussian HMM (Time-Aware)
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'Results_GaussianHMM' AND schema_id = SCHEMA_ID('RegimeModeling'))
BEGIN
    CREATE TABLE [RegimeModeling].[Results_GaussianHMM](
        [RunID] [int] NOT NULL,
        [LogLikelihood] [float] NULL,
        [AIC] [float] NULL,
        [BIC] [float] NULL,
        [Converged] [bit] NULL,
        [StartProb] [nvarchar](max) NULL, -- JSON: Initial state probabilities
        [TransMat] [nvarchar](max) NULL, -- JSON: Transition matrix
        [Means] [nvarchar](max) NULL,     -- JSON: Gaussian means
        [Covars] [nvarchar](max) NULL,    -- JSON: Gaussian covariances
        CONSTRAINT [PK_Results_GaussianHMM] PRIMARY KEY CLUSTERED ([RunID] ASC),
        CONSTRAINT [FK_Results_GaussianHMM_Runs] FOREIGN KEY ([RunID]) REFERENCES [RegimeModeling].[Runs] ([RunID])
    );
END
GO

-- 3.3. Spectral Clustering HMM (Graph-Theoretic)
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'Results_SpectralHMM' AND schema_id = SCHEMA_ID('RegimeModeling'))
BEGIN
    CREATE TABLE [RegimeModeling].[Results_SpectralHMM](
        [RunID] [int] NOT NULL,
        [EigenGap] [float] NULL,          -- Metric to determine cluster quality
        [AffinityMatrix_Hash] [nvarchar](64) NULL, -- Checksum of the graph
        [TransMat] [nvarchar](max) NULL,  -- JSON: Derived transition matrix
        [SpectralEmbeddings] [nvarchar](max) NULL, -- JSON: Path to file or raw vectors
        [Converged] [bit] NULL,
        CONSTRAINT [PK_Results_SpectralHMM] PRIMARY KEY CLUSTERED ([RunID] ASC),
        CONSTRAINT [FK_Results_SpectralHMM_Runs] FOREIGN KEY ([RunID]) REFERENCES [RegimeModeling].[Runs] ([RunID])
    );
END
GO

-- 3.4. Mixture VAE (Deep Generative)
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'Results_MixtureVAE' AND schema_id = SCHEMA_ID('RegimeModeling'))
BEGIN
    CREATE TABLE [RegimeModeling].[Results_MixtureVAE](
        [RunID] [int] NOT NULL,
        [FinalELBO] [float] NULL,         -- Total Loss
        [ReconstructionLoss] [float] NULL, -- MSE part
        [KLDivergence] [float] NULL,      -- Regularization part
        [StateLoss] [float] NULL,         -- Temporal regularization part (Nie et al.)
        [LatentDim] [int] NULL,           -- Size of z
        [EncoderWeightsPath] [nvarchar](255) NULL, -- Path to .pt file
        [DecoderWeightsPath] [nvarchar](255) NULL, -- Path to .pt file
        [N_Epochs] [int] NULL,
        CONSTRAINT [PK_Results_MixtureVAE] PRIMARY KEY CLUSTERED ([RunID] ASC),
        CONSTRAINT [FK_Results_MixtureVAE_Runs] FOREIGN KEY ([RunID]) REFERENCES [RegimeModeling].[Runs] ([RunID])
    );
END
GO

-- =============================================
-- 4. Regime Sequence Storage (Universal Output)
-- All models output a sequence of states. We store it here.
-- =============================================
IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'RegimeSequences' AND schema_id = SCHEMA_ID('RegimeModeling'))
BEGIN
    CREATE TABLE [RegimeModeling].[RegimeSequences](
        [SequenceID] [bigint] IDENTITY(1,1) NOT NULL,
        [RunID] [int] NOT NULL,
        [Date] [date] NOT NULL,
        [PredictedRegime] [int] NOT NULL,     -- The hard label (0, 1, 2...)
        [RegimeProbability] [nvarchar](max) NULL, -- JSON array: [0.1, 0.8, 0.1] (Prob of being in each state)
        CONSTRAINT [PK_RegimeSequences] PRIMARY KEY CLUSTERED ([SequenceID] ASC),
        CONSTRAINT [FK_RegimeSequences_Runs] FOREIGN KEY ([RunID]) REFERENCES [RegimeModeling].[Runs] ([RunID])
    );
    -- Index for fast backtesting queries
    CREATE NONCLUSTERED INDEX [IX_RegimeSequences_RunID_Date] ON [RegimeModeling].[RegimeSequences] ([RunID], [Date]);
END
GO