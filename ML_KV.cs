using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace MIKV
{
    // Описываем структуру данных что подаем на вход
    public class HouseDate
    {
        [LoadColumn(0)] public float Size { get; set; } // Площадь квадратных метров
        [LoadColumn(1)] public float Price { get; set; } // Цена 
    }
    public class Prediction
    {
        [ColumnName("Score")] public float Price { get; set; } // Цена изходя из предсказания
    }
    internal class Program
    {
        static void Main(string[] args)
        {
            var context = new MLContext(); // Главный обьект библиотеки ML
                                           // данные для обучения (мини база данных знаний)
            var data = new[]
            {
                    new HouseDate{Size=30,Price=3.0f}, // Площадь 30 кв. метров, цена 3 миллиона и т.д
                    new HouseDate{Size=45,Price=4.5f},
                    new HouseDate{Size=60,Price=6.0f},
                    new HouseDate{Size=80,Price=8.0f},
                    new HouseDate{Size=100,Price=10.0f}
                };
            // загружаем данные в память
            var trainingData = context.Data.LoadFromEnumerable(data);
            // говорим модели машшиного обучения что Size это признак для расчета стоимости а Price это цель получения 
            var pipeline = context.Transforms.Concatenate("Features", "Size").Append(context.Regression.Trainers.Sdca(labelColumnName: "Price", maximumNumberOfIterations: 100));
            var model = pipeline.Fit(trainingData);// Запускаем обучение модели
            //Интерактив с пользователем
            Console.WriteLine("--------Нейросеть риэлтор готова к работе");
            while (true)
            {
                Console.Write("\nВведите площадь квартиры(кв.м.) или 0 для выхода");
                string input = Console.ReadLine();
                if (float.TryParse(input, out float userSize) && userSize > 0)
                {
                    //создаем функцию предсказания на основе обученной модели
                    var predictionEngine = context.Model.CreatePredictionEngine<HouseDate, Prediction>(model);
                    //делаем прогноз для веденного числа
                    var resilt = predictionEngine.Predict(new HouseDate { Size = userSize });
                    Console.WriteLine($"Прогноз нейросети: такая квартира стоит примерно: {resilt.Price:F2}");
                }
                else break;
            }
        }
    }
}