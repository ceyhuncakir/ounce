"""Ready-made hooks for training frameworks.

Each one lives in its own module and imports its framework only when used::

    from ounce.integrations.transformers import OunceCallback   # Hugging Face Trainer
    from ounce.integrations.lightning import OunceLogger        # PyTorch Lightning
"""
