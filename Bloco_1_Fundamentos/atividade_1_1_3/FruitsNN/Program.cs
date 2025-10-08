using System;
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.functional;

record Fruit(string Name, List<string> Colors, string Shape, string Size);

// MLP: Linear -> ReLU -> Linear
sealed class MLP : Module<Tensor, Tensor>
{
    private readonly Module<Tensor, Tensor> fc1;
    private readonly Module<Tensor, Tensor> fc2;

    public MLP(int inputDim, int hidden, int numClasses) : base("mlp")
    {
        fc1 = Linear(inputDim, hidden);
        fc2 = Linear(hidden, numClasses);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        var x = fc1.forward(input);
        x = relu(x);
        x = fc2.forward(x);
        return x; // logits
    }
}

class Program
{
    static readonly List<Fruit> FRUITS = new()
    {
        new Fruit("maçã",    new(){"vermelha", "verde"}, "esférica",  "médio"),
        new Fruit("banana",  new(){"amarela"},            "alongada",  "médio"),
        new Fruit("cereja",  new(){"vermelha"},           "esférica",  "pequeno"),
        new Fruit("melancia",new(){"verde", "vermelha"},  "ovóide",    "grande"),
        new Fruit("uva",     new(){"roxa", "verde"},      "esférica",  "pequeno"),
        new Fruit("laranja", new(){"laranja"},            "esférica",  "médio"),
        new Fruit("pera",    new(){"verde", "amarela"},   "alongada",  "médio"),
        new Fruit("abacaxi", new(){"amarelo", "marrom"},  "cilíndrica","grande"),
        new Fruit("morango", new(){"vermelha"},           "cônica",    "pequeno"),
        new Fruit("kiwi",    new(){"marrom", "verde"},    "oval",      "pequeno"),
    };

    static void Main(string[] args)
    {
        // 1) Inicializa backend nativo CPU ANTES de criar tensores
        torch.InitializeDeviceType(TorchSharp.DeviceType.CPU);

        // 2) Vocabulários
        var colorVocab = FRUITS.SelectMany(f => f.Colors).Distinct().OrderBy(s => s).ToList();
        var shapeVocab = FRUITS.Select(f => f.Shape).Distinct().OrderBy(s => s).ToList();
        var sizeVocab = FRUITS.Select(f => f.Size).Distinct().OrderBy(s => s).ToList();
        var labelVocab = FRUITS.Select(f => f.Name).Distinct().OrderBy(s => s).ToList();

        int colorDim = colorVocab.Count;
        int shapeDim = shapeVocab.Count;
        int sizeDim = sizeVocab.Count;
        int inputDim = colorDim + shapeDim + sizeDim;
        int numClasses = labelVocab.Count;

        Console.WriteLine("=== Vocabulários ===");
        Console.WriteLine("Cores:   " + string.Join(", ", colorVocab));
        Console.WriteLine("Shapes:  " + string.Join(", ", shapeVocab));
        Console.WriteLine("Sizes:   " + string.Join(", ", sizeVocab));
        Console.WriteLine("Labels:  " + string.Join(", ", labelVocab));
        Console.WriteLine($"inputDim={inputDim}, numClasses={numClasses}\n");

        // 3) Vetorizar dataset e treinar
        var (X, y) = BuildTensors(FRUITS, colorVocab, shapeVocab, sizeVocab, labelVocab, inputDim);

        var device = cuda.is_available() ? CUDA : CPU;
        Console.WriteLine($"Usando device: {device.type}");
        var model = new MLP(inputDim, hidden: 8, numClasses).to(device);

        var criterion = CrossEntropyLoss();
        var optimizer = optim.Adam(model.parameters(), lr: 0.01);

        var Xd = X.to(device);
        var yd = y.to(device);

        int epochs = 500;
        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            model.train();
            optimizer.zero_grad();
            var logits = model.call(Xd);
            var loss = criterion.call(logits, yd);
            loss.backward();
            optimizer.step();

            if (epoch % 50 == 0)
            {
                var acc = Accuracy(logits, yd);
                Console.WriteLine($"epoch {epoch,3} | loss={loss.ToSingle():F4} | acc={acc:P1}");
            }
        }

        model.eval();
        var logitsFinal = model.call(Xd);
        var accFinal = Accuracy(logitsFinal, yd);
        Console.WriteLine($"\nAcurácia final (treino): {accFinal:P2}");

        // 4) CLI: --colors "c1,c2" --shape "..." --size "..."
        var (cliColors, cliShape, cliSize) = ParseCli(args);

        if (!string.IsNullOrWhiteSpace(cliColors) &&
            !string.IsNullOrWhiteSpace(cliShape) &&
            !string.IsNullOrWhiteSpace(cliSize))
        {
            PredictAndPrint(model, labelVocab, colorVocab, shapeVocab, sizeVocab, inputDim,
                SplitColors(cliColors), cliShape!, cliSize!, device, "CLI");
        }
        else
        {
            // Exemplo padrão
            PredictAndPrint(model, labelVocab, colorVocab, shapeVocab, sizeVocab, inputDim,
                new List<string> { "laranja" }, "esférica", "médio", device, "Exemplo padrão");
            Console.WriteLine("\nUso CLI:");
            Console.WriteLine(@"  dotnet run -- --colors ""verde,amarela"" --shape ""alongada"" --size ""médio""");
        }
    }

    // ---------- CLI ----------
    static (string? colors, string? shape, string? size) ParseCli(string[] args)
    {
        string? colors = null, shape = null, size = null;
        for (int i = 0; i < args.Length; i++)
        {
            var a = args[i];
            if (a == "--colors" && i + 1 < args.Length)
                colors = args[++i];
            else if (a == "--shape" && i + 1 < args.Length)
                shape = args[++i];
            else if (a == "--size" && i + 1 < args.Length)
                size = args[++i];
        }
        return (colors, shape, size);
    }

    static List<string> SplitColors(string s) =>
        s.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).ToList();

    static void PredictAndPrint(
        Module<Tensor, Tensor> model,
        List<string> labelVocab,
        List<string> colorVocab,
        List<string> shapeVocab,
        List<string> sizeVocab,
        int inputDim,
        List<string> colors,
        string shape,
        string size,
        Device device,
        string title)
    {
        var vec = VectorizeSample(colors, shape, size, colorVocab, shapeVocab, sizeVocab, inputDim);
        var t = tensor(vec, dtype: ScalarType.Float32).unsqueeze(0).to(device);
        var probs = model.call(t).softmax(1).cpu();
        var predIdx = probs.argmax(1).ToInt32();
        var predLabel = labelVocab[predIdx];

        Console.WriteLine($"\n=== Predição ({title}) ===");
        Console.WriteLine($"Entrada -> colors=[{string.Join(",", colors)}], shape='{shape}', size='{size}'");
        Console.WriteLine($"Pred: {predLabel}");
        Console.WriteLine("Probabilidades:");
        var p = probs.data<float>().ToArray();
        for (int i = 0; i < labelVocab.Count; i++)
            Console.WriteLine($"  {labelVocab[i],-8}: {p[i]:F3}");
    }

    // ---------- Helpers ----------
    static (Tensor X, Tensor y) BuildTensors(
        List<Fruit> fruits,
        List<string> colorVocab,
        List<string> shapeVocab,
        List<string> sizeVocab,
        List<string> labelVocab,
        int inputDim)
    {
        int n = fruits.Count;
        var rows = new List<float[]>(n);
        var labels = new long[n];

        for (int i = 0; i < n; i++)
        {
            var f = fruits[i];
            rows.Add(VectorizeSample(f.Colors, f.Shape, f.Size, colorVocab, shapeVocab, sizeVocab, inputDim));
            labels[i] = labelVocab.IndexOf(f.Name);
        }

        var X = tensor(rows.SelectMany(r => r).ToArray(), new long[] { n, inputDim }, dtype: ScalarType.Float32);
        var y = tensor(labels, dtype: ScalarType.Int64);
        return (X, y);
    }

    static float[] VectorizeSample(
        List<string> colors,
        string shape,
        string size,
        List<string> colorVocab,
        List<string> shapeVocab,
        List<string> sizeVocab,
        int inputDim)
    {
        var vec = new float[inputDim];

        // Cores: multi-hot
        for (int i = 0; i < colorVocab.Count; i++)
            if (colors.Contains(colorVocab[i], StringComparer.OrdinalIgnoreCase))
                vec[i] = 1f;

        int offset = colorVocab.Count;

        // Shape: one-hot
        int shapeIdx = shapeVocab.IndexOf(shape);
        if (shapeIdx >= 0)
            vec[offset + shapeIdx] = 1f;
        offset += shapeVocab.Count;

        // Size: one-hot
        int sizeIdx = sizeVocab.IndexOf(size);
        if (sizeIdx >= 0)
            vec[offset + sizeIdx] = 1f;

        return vec;
    }

    static double Accuracy(Tensor logits, Tensor yTrue)
    {
        using var preds = logits.argmax(1);
        using var eq = preds.eq(yTrue);
        var correct = eq.sum().ToInt64();
        var total = yTrue.shape[0];
        return (double)correct / total;
    }
}
