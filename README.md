# small_laguage_model

### Note on Code Organization and Duplication of Certain Classes

Initially, the project was designed with a separation of responsibilities across multiple files in order to maintain a clear, modular, and easy-to-maintain architecture. The model classes, particularly `GPTLanguageModel`, were intended to be defined in a separate file (`models.py`) and then imported into the main training file (`train.ipynb`).

However, during the execution of the training process on the Google Colab GPU connected to VS Code, an import error occurred (`ModuleNotFoundError: No module named 'models'`). This issue was related to the accessibility of the file from the remote execution environment.

To avoid interrupting the development process and continue training the Small Language Model, I decided to temporarily copy the required classes directly into the training notebook.

This code duplication is therefore intentional and represents a practical workaround related to the execution environment configuration, rather than an initial design choice.

**The original objective remains to maintain a modular architecture**, in which the different components of the project are organized into separate files to improve code readability, reusability, and maintainability.
