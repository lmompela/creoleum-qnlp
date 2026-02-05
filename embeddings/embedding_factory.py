import pennylane as qml

def get_embedding(num_features: int, entangled: bool = False):
    dev = qml.device("default.qubit", wires=num_features)

    @qml.qnode(dev)
    def quantum_embedding(x):
        for i in range(num_features):
            qml.RX(x[i], wires=i)
        
        if entangled:
            for i in range(num_features - 1):
                qml.CNOT(wires=[i, i+1])

        return [qml.expval(qml.PauliZ(i)) for i in range(num_features)]
    return quantum_embedding
