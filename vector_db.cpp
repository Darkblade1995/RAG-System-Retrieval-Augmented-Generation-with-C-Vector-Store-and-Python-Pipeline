

 
#include <fstream>
#include <vector>
#include <string>
#include <iostream>
 




struct VectorEntry {
    int                  id;
    std::vector<float>   embedding;  
    std::string          text;
};
 


void saveVectorDB(const std::vector<VectorEntry>& db, const std::string& filename) {
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) {
        std::cerr << "Error: no se pudo abrir " << filename << " para escritura.\n";
        return;
    }
 
    for (const auto& entry : db) {
        
        out.write(reinterpret_cast<const char*>(&entry.id), sizeof(entry.id));
 
       
        int dim = static_cast<int>(entry.embedding.size());
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
 
        
        out.write(reinterpret_cast<const char*>(entry.embedding.data()), dim * sizeof(float));
 
       
        int text_len = static_cast<int>(entry.text.size());
        out.write(reinterpret_cast<const char*>(&text_len), sizeof(text_len));
        out.write(entry.text.data(), text_len);
    }
 
    out.close();
    std::cout << "✅ Base de vectores guardada en: " << filename << "\n";
    std::cout << "   Total de entradas: " << db.size() << "\n";
}
 



void printVectorDB(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Error: no se pudo abrir " << filename << " para lectura.\n";
        return;
    }
 
    std::cout << "\n Verificando contenido de " << filename << ":\n";
    int entry_count = 0;
    while (true) {
        int id;
        if (!in.read(reinterpret_cast<char*>(&id), sizeof(id))) break;
 
        int dim;
        in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
 
        std::vector<float> embedding(dim);
        in.read(reinterpret_cast<char*>(embedding.data()), dim * sizeof(float));
 
        int text_len;
        in.read(reinterpret_cast<char*>(&text_len), sizeof(text_len));
 
        std::string text(text_len, '\0');
        in.read(&text[0], text_len);
 
        std::cout << "  Chunk #" << id << " | dims=" << dim << " | texto: \"" << text << "\"\n";
        entry_count++;
    }
    in.close();
    std::cout << "   Total leido: " << entry_count << " entradas.\n";
}
 

int main() {

    std::vector<VectorEntry> vectorDB = {
        { 1, {25.0f, 38.0f, 96.0f}, "Tiberio fue el segundo emperador de Roma, sucesor de Augusto."},
        { 2, {12.0f, 47.0f, 81.0f}, "Tiberio nacio el 16 de noviembre del año 42 a.C. en Roma."},
        { 3, {33.0f, 22.0f, 75.0f}, "La madre de Tiberio fue Livia Drusila, quien luego se caso con el emperador Augusto."},
        { 4, {18.0f, 55.0f, 60.0f}, "Tiberio fue adoptado por Augusto en el año 4 d.C. como su heredero oficial."},
        { 5, {40.0f, 30.0f, 88.0f}, "Antes de ser emperador, Tiberio fue un destacado general en las campañas de Germania."},
        { 6, {22.0f, 61.0f, 47.0f}, "El reinado de Tiberio comenzo en el año 14 d.C. tras la muerte de Augusto."},
        { 7, {55.0f, 18.0f, 70.0f}, "Tiberio tuvo una relacion tensa y conflictiva con el Senado romano."},
        { 8, {31.0f, 44.0f, 59.0f}, "Tiberio se retiro a la isla de Capri en el año 26 d.C. y goberno desde alli."},
        { 9, {47.0f, 27.0f, 83.0f}, "Durante su retiro en Capri, Sejano concentro el poder en Roma actuando como regente."},
        {10, {14.0f, 52.0f, 66.0f}, "Sejano fue ejecutado en el año 31 d.C. tras ser acusado de conspirar contra Tiberio."},
        {11, {38.0f, 35.0f, 91.0f}, "El hijo biologico de Tiberio, Druso el Joven, murio en el año 23 d.C."},
        {12, {29.0f, 48.0f, 54.0f}, "Germanico, sobrino adoptivo de Tiberio, fue un popular general muy querido por el pueblo."},
        {13, {61.0f, 21.0f, 78.0f}, "Tiberio fue conocido por su austeridad, desconfianza y caracter reservado."},
        {14, {43.0f, 39.0f, 62.0f}, "Los ultimos años del reinado de Tiberio estuvieron marcados por juicios por traicion."},
        {15, {17.0f, 58.0f, 85.0f}, "Tiberio murio el 16 de marzo del año 37 d.C. en Miseno, a los 77 años de edad."},
    };
 
    saveVectorDB(vectorDB, "vector_db.bin");
    printVectorDB("vector_db.bin");
 
    return 0;
}